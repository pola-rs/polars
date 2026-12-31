"""
Iceberg scan planning with the `polars_iceberg` I/O plugin.

Used by `IcebergScanResolver` in place of PyIceberg's `plan_files()`. Selected by
`POLARS_ICEBERG_PLANNER`: `plugin` requires the plugin, `pyiceberg` never uses it, and
unset uses it when available, otherwise falls back to PyIceberg with a
`PerformanceWarning`. Unless the plugin is required, tables with features it does not
support (e.g. equality deletes, before `iceberg.v2`) are planned with PyIceberg.

With `iceberg.v2` the plugin also loads tables given as the path of a metadata file
(`open_table`), without PyIceberg. With `pyiceberg-load`, PyIceberg loads these tables
and the plugin still plans the scans when it can. This value is temporary, until
PyIceberg no longer loads such tables.

The plugin is called through the minimal FFI contract of the newest plugin ID shared by
this Polars (`plr._IO_PLUGIN_IDS`) and the plugin
(`polars_iceberg._polars_io_plugin_ids`); see `polars-io-ext-ffi`.

The handshake (`_polars_io_plugin_ids`, `_capsule(id)`) never changes. Plugin IDs end
in `.v<N>`, which only orders them for error messages.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from polars._utils.logging import eprint, verbose
from polars._utils.wrap import wrap_ldf
from polars._warnings import issue_warning
from polars.exceptions import ComputeError, PerformanceWarning
from polars.io.cloud.credential_provider._builder import (
    _init_credential_provider_builder,
)
from polars.io.iceberg._cache import (
    _BUILTIN_FILE_IO_CLASSES,
    get_metadata_file_cache,
    plugin_storage_scope,
)
from polars.io.scan_options.cast_options import ScanCastOptions

if TYPE_CHECKING:
    from collections.abc import Mapping

    import pyiceberg.expressions
    import pyiceberg.table

    from polars import LazyFrame
    from polars._plr import PyIcebergCatalogTable, PyIcebergTable
    from polars._typing import RowLineageColumns, StorageOptionsDict
    from polars.io.iceberg._catalog_resolver import IcebergRestAddress
    from polars.io.iceberg._time_travel import TableVersion

# Python distribution name of the plugin, as used with pip.
PLUGIN_PACKAGE_NAME = "polars_iceberg"

# Oldest `polars_iceberg` release providing each plugin ID this Polars supports, for
# install hints.
_MIN_PLUGIN_VERSION: dict[str, str] = {
    "polars.io_plugin.iceberg.v1": "0.1.0",
    "polars.io_plugin.iceberg.v2": "0.2.0",
}

PLANNER_ENV_VAR = "POLARS_ICEBERG_PLANNER"
# PyIceberg loads the tables, the plugin plans the scans when it can.
_PYICEBERG_LOAD = "pyiceberg-load"
_IO_IMPL = "py-io-impl"
# Testing only: passed to the plugin as `testing_fail` (values defined by the plugin).
_TESTING_FAIL_ENV_VAR = "POLARS_ICEBERG_PLUGIN_TESTING_FAIL"


def use_plugin_planner() -> bool:
    """
    Whether scans are planned with the plugin.

    `POLARS_ICEBERG_PLANNER=plugin` always uses it (`plugin_scan` raises if it is
    unavailable), `pyiceberg` never does. When unset, the plugin is used if it is
    installed and compatible; otherwise a `PerformanceWarning` is issued and PyIceberg
    plans the scan.
    """
    planner = _planner()

    if planner and planner != _PYICEBERG_LOAD:
        return planner == "plugin"

    import polars._plr as plr

    # Without plugin support in this build, installing the plugin would not help.
    if not hasattr(plr, "_iceberg_plugin_scan"):
        return False

    try:
        _plugin_capsule(plr._IO_PLUGIN_IDS)
    # Not only a missing or incompatible plugin: a broken install (e.g. an extension
    # module that fails to load) must not fail scans that PyIceberg can plan.
    except Exception as e:
        issue_warning(
            f"{e}. Planning the Iceberg scan with PyIceberg instead, which is slower. "
            f"Set {PLANNER_ENV_VAR}=pyiceberg to silence this warning.",
            PerformanceWarning,
        )
        return False

    return True


def plugin_planner_required() -> bool:
    """
    Whether `POLARS_ICEBERG_PLANNER=plugin` is set.

    If not, scans of tables with features the plugin does not support (it raises
    `NotImplementedError`) fall back to PyIceberg.
    """
    return _planner() == "plugin"


def _planner() -> str | None:
    planner = os.getenv(PLANNER_ENV_VAR)

    values = ("plugin", "pyiceberg", _PYICEBERG_LOAD)
    if planner not in (None, "", *values):
        msg = (
            f"iceberg: unknown value for {PLANNER_ENV_VAR}: "
            f"'{planner}', expected one of {values}"
        )
        raise ValueError(msg)

    return planner or None


def why_pyiceberg_loads() -> str | None:
    """Why PyIceberg loads tables, or None if the plugin does."""
    if (planner := _planner()) in ("pyiceberg", _PYICEBERG_LOAD):
        return f"{PLANNER_ENV_VAR}={planner} is set"

    try:
        plugin_id, _ = _shared_plugin_id(_plr()._IO_PLUGIN_IDS)
    except ModuleNotFoundError:
        state = "not installed"
    # Also reported by `use_plugin_planner` or `plugin_scan`.
    except Exception as e:
        return str(e)
    else:
        if _id_version(plugin_id) > 1:
            return None
        state = "too old"
    version = _MIN_PLUGIN_VERSION["polars.io_plugin.iceberg.v2"]
    return (
        f"the {PLUGIN_PACKAGE_NAME} plugin, which loads Iceberg tables, is {state}; "
        f"`pip install --upgrade '{PLUGIN_PACKAGE_NAME}>={version}'`"
    )


_logged_settings: str | None = None


def log_settings() -> None:
    """Log what decides how tables are loaded: once, and again after a change."""
    global _logged_settings

    from polars.io.iceberg import _catalog_resolver as resolvers

    try:
        plugin, _ = _shared_plugin_id(_plr()._IO_PLUGIN_IDS)
    except Exception as e:
        plugin = type(e).__name__
    reason = why_pyiceberg_loads()
    settings = (
        f"iceberg settings: plugin: {plugin}, "
        f"{PLANNER_ENV_VAR}: {_planner() or 'unset'}, "
        f"REST resolver: {resolvers.ICEBERG_REST_RESOLVER is not None}, "
        f"catalog resolver: {resolvers.ICEBERG_CATALOG_RESOLVER is not None}, "
        f"tables without PyIceberg: {'yes' if reason is None else f'no, {reason}'}"
    )
    if settings != _logged_settings:
        _logged_settings = settings
        eprint(settings)


def plugin_plans_schema_ids() -> bool:
    """Whether the plugin plans a snapshot with another schema than its own."""
    plugin_id, _ = _shared_plugin_id(_plr()._IO_PLUGIN_IDS)
    return _id_version(plugin_id) > 1


def local_without_dot_dot(location: str) -> str:
    """A local path or `file:` URI with its `..` segments applied by the filesystem."""
    prefix = m.group() if (m := re.match(r"file:(//)?", location)) else ""
    path = location.removeprefix(prefix)
    if (
        ".." not in re.split(r"[/\\]", path)
        or (prefix and not Path(path).is_absolute())
        or (not prefix and "://" in path)
    ):
        return location
    return prefix + str(Path(path).resolve())


class LoadedRefusal(NotImplementedError):
    """PyIceberg has to load a table that the plugin read."""

    def __init__(self, msg: str, metadata_bytes: bytes) -> None:
        super().__init__(msg)
        self.metadata_bytes = metadata_bytes


def load_catalog_table(
    catalog_name: str,
    address: IcebergRestAddress | None,
    identifier: str | tuple[str, ...],
) -> PyIcebergCatalogTable:
    """Ask the catalog of a REST address for a table."""
    if address is None:
        msg = f"the Iceberg catalog {catalog_name!r} has no REST address any more"
        raise ComputeError(msg)
    if verbose():
        eprint(f"load_catalog_table: {identifier!r} of catalog {catalog_name!r}")
    parts = identifier.split(".") if isinstance(identifier, str) else [*identifier]
    table: PyIcebergCatalogTable = _plr().PyIcebergCatalogTable(
        catalog_name, address, parts
    )
    return table


# Object store options that the storage of a catalog table with credentials has.
_VENDED_OPTIONS: Final = frozenset(
    (
        "aws_access_key_id",
        "aws_secret_access_key",
        "aws_session_token",
        "aws_region",
        "aws_endpoint_url",
        "azure_storage_sas_key",
        # The URL of a file names the account.
        "azure_storage_account_name",
        "bearer_token",
    )
)


def _refuse_catalog_table(table: PyIcebergCatalogTable) -> None:
    """Raise `NotImplementedError` if PyIceberg has to read a table of a catalog."""
    if (reason := table.refusal()) is not None:
        raise NotImplementedError(reason)
    properties = table.storage_properties()
    file_io = properties.get(_IO_IMPL)
    if file_io is not None and file_io not in _BUILTIN_FILE_IO_CLASSES:
        msg = f"iceberg: unsupported: custom PyIceberg FileIO ({file_io})"
        raise NotImplementedError(msg)
    options = _catalog_storage_options(properties, table.location())
    used = _VENDED_OPTIONS if table.has_credentials() else frozenset()
    if unused := sorted(options.keys() - used):
        msg = f"iceberg: unsupported: storage settings of the catalog: {unused}"
        raise NotImplementedError(msg)


def open_table(
    source: str | PyIcebergCatalogTable,
    *,
    snapshot_id: int | None,
    schema_id: int | None,
    version: TableVersion | None,
    user_storage_options: StorageOptionsDict | None,
) -> PyIcebergTable | None:
    """
    Load the table of a metadata file with the plugin. None if the plugin is broken.

    `source` is the location of the file, or the table as its catalog gave it. The
    snapshot is `snapshot_id` read with schema `schema_id`, or the one of a `ref`
    or `timestamp` version. Raises `NotImplementedError` if PyIceberg has to load it.
    """
    if snapshot_id is not None and not -(2**63) <= snapshot_id < 2**63:
        msg = f"iceberg snapshot ID not found: {snapshot_id}"
        raise ValueError(msg)

    plr = _plr()
    try:
        capsule = _plugin_capsule(plr._IO_PLUGIN_IDS)
    # Reported by `use_plugin_planner` or `plugin_scan`.
    except Exception:
        return None
    kind, value = version or (None, None)
    assert kind in (None, "ref", "timestamp")
    timestamp = value if kind == "timestamp" else None
    assert timestamp is None or isinstance(timestamp, int)
    pin = {
        "snapshot_id": snapshot_id,
        "schema_id": schema_id,
        "ref": str(value) if kind == "ref" else None,
        "timestamp": timestamp,
    }
    if not isinstance(source, str):
        _refuse_catalog_table(source)
    storage = table_storage(source, user_storage_options)
    if isinstance(source, str):
        location = source
        table = plr.PyIcebergTable(
            capsule, metadata_location=location, **pin, **storage
        )
    else:
        location = source.location()
        table = plr.PyIcebergTable.of_catalog(capsule, source, **pin, **storage)

    # PyIceberg also configures storage from the table's own properties.
    user, own = user_storage_options or {}, table.properties()
    if own.get(_IO_IMPL) or (
        _storage_options(user, location, user_storage_options)
        != _storage_options({**user, **own}, location, user_storage_options)
    ):
        msg = "iceberg: unsupported: storage settings in the table properties"
        if not isinstance(source, str):
            raise NotImplementedError(msg)
        raise LoadedRefusal(msg, table.metadata_bytes())
    return table


def table_storage(
    source: str | PyIcebergCatalogTable,
    user_storage_options: StorageOptionsDict | None,
) -> dict[str, Any]:
    """Storage and cache arguments of `PyIcebergTable`, from the current environment."""
    if isinstance(source, str):
        metadata_location = source
    elif source.has_credentials():
        # The table has its storage. Files read with these credentials are not cached.
        return {
            "storage_options": None,
            "credential_provider": None,
            "metadata_cache": None,
            "metadata_cache_scope": None,
        }
    else:
        # The catalog may give no metadata location.
        metadata_location = source.location()
    storage_options = _storage_options(
        user_storage_options or {}, metadata_location, user_storage_options
    )
    metadata_cache = get_metadata_file_cache()
    scope = (
        plugin_storage_scope(None, user_storage_options)
        if metadata_cache.enabled
        else None
    )
    return {
        "storage_options": storage_options or None,
        "credential_provider": _init_credential_provider_builder(
            "auto", metadata_location, storage_options, "scan_iceberg"
        ),
        "metadata_cache": metadata_cache.plugin_cache() if scope is not None else None,
        "metadata_cache_scope": scope,
    }


def plugin_scan(
    tbl: pyiceberg.table.Table,
    *,
    snapshot_id: int | None,
    from_snapshot_id_exclusive: int | None,
    to_snapshot_id_inclusive: int | None,
    projection: list[str] | None,
    filter_columns: list[str] | None,
    statistics_columns: list[str] | None,
    iceberg_table_filter: pyiceberg.expressions.BooleanExpression | None,
    limit: int | None,
    use_metadata_statistics: bool,
    fast_deletion_count: bool,
    user_storage_options: StorageOptionsDict | None,
    catalog_name: str | None = None,
    schema_id: int | None = None,
    row_lineage: RowLineageColumns | None = None,
) -> LazyFrame:
    """
    Plan the scan of `tbl` with the plugin; returns the native parquet scan.

    `schema_id` reads the snapshot with another schema of the table (`iceberg.v2`).
    """
    from polars.io.iceberg._credentials import renewing_credential_provider
    from polars.io.iceberg._utils import name_mapping_by_field_id

    plr = _plr()
    plugin_id, capsule = _plugin_id_and_capsule(plr._IO_PLUGIN_IDS)
    if verbose():
        eprint(f"IcebergScanResolver: to_dataset_scan(): plugin ID: {plugin_id}")

    # The plugin reads metadata with Polars' storage, configured from the FileIO's
    # properties; a custom FileIO may read from storage that Polars cannot access.
    file_io_class = f"{type(tbl.io).__module__}.{type(tbl.io).__qualname__}"
    if file_io_class not in _BUILTIN_FILE_IO_CLASSES:
        msg = f"iceberg: unsupported: custom PyIceberg FileIO ({file_io_class})"
        raise NotImplementedError(msg)

    if tbl.metadata_location is None:
        # E.g. loaded from a REST catalog that does not return it.
        msg = "iceberg: unsupported: table without a metadata location"
        raise NotImplementedError(msg)
    metadata_location = tbl.metadata_location

    storage_options = _storage_options(
        tbl.io.properties, metadata_location, user_storage_options
    )
    # Renewed for the table's location, which its metadata and data files are under,
    # rather than for one metadata file.
    storage_options, renewing_provider = renewing_credential_provider(
        tbl,
        storage_options,
        user_storage_options,
        _table_location(tbl),
        catalog_name=catalog_name,
    )
    credential_provider = _init_credential_provider_builder(
        renewing_provider, metadata_location, storage_options, "scan_iceberg"
    )

    # Immutable metadata files are cached across scans with the same storage
    # configuration, as with the PyIceberg planner.
    metadata_cache = get_metadata_file_cache()
    metadata_cache_scope = (
        plugin_storage_scope(tbl.io, user_storage_options)
        if metadata_cache.enabled
        else None
    )

    try:
        return wrap_ldf(
            plr._iceberg_plugin_scan(
                capsule,
                # The `iceberg.v1` request (`polars_io_ext_ffi::iceberg_v1::Request`).
                metadata_location=metadata_location,
                snapshot_id=snapshot_id,
                from_snapshot_id_exclusive=from_snapshot_id_exclusive,
                to_snapshot_id_inclusive=to_snapshot_id_inclusive,
                projection=projection,
                filter_columns=filter_columns,
                statistics_columns=statistics_columns,
                row_filter=(
                    _row_filter_json(iceberg_table_filter)
                    if iceberg_table_filter is not None
                    else None
                ),
                limit=limit,
                use_metadata_statistics=use_metadata_statistics,
                fast_deletion_count=fast_deletion_count,
                verbose=verbose(),
                testing_fail=os.getenv(_TESTING_FAIL_ENV_VAR) or None,
                source_url=metadata_location,
                storage_options=storage_options or None,
                credential_provider=credential_provider,
                cast_options=ScanCastOptions._default_iceberg(),
                metadata_cache=(
                    metadata_cache.plugin_cache()
                    if metadata_cache_scope is not None
                    else None
                ),
                metadata_cache_scope=metadata_cache_scope,
                name_mapping=name_mapping_by_field_id(tbl),
                schema_id=schema_id,
                row_lineage=row_lineage,
            )
        )
    except NotImplementedError as e:
        # `iceberg.v1` refuses equality deletes, position delete files of several data
        # files and a schema ID, which `iceberg.v2` plans.
        newest = max(plr._IO_PLUGIN_IDS, key=_id_version)
        if (
            _id_version(plugin_id) > 1
            or newest not in _MIN_PLUGIN_VERSION
            or not any(
                refusal in str(e)
                for refusal in (
                    "equality delete files",
                    "not limited to one data file",
                    "another schema than its own",
                )
            )
        ):
            raise
        msg = (
            f"{e} (the installed {PLUGIN_PACKAGE_NAME} provides {plugin_id}; "
            f"`pip install --upgrade '{PLUGIN_PACKAGE_NAME}>="
            f"{_MIN_PLUGIN_VERSION[newest]}'` provides {newest})"
        )
        raise NotImplementedError(msg) from e


_AZURE_SCHEMES = ("abfs", "abfss", "adl", "az", "azure", "wasb", "wasbs")
_ADLS_SAS_TOKEN = "adls.sas-token"

# FileIO properties that PyIceberg honours and that have no object store equivalent,
# by URL scheme.
_UNSUPPORTED_IO_PROPERTIES: dict[tuple[str, ...], tuple[str, ...]] = {
    ("s3", "s3a", "s3n"): (
        # Remote signing (PyIceberg only signs with `s3.signer` set).
        "s3.signer",
        "s3.role-arn",
        "s3.role-session-name",
        "s3.profile-name",
        "client.role-arn",
        "client.role-session-name",
        "client.profile-name",
    ),
    _AZURE_SCHEMES: (
        "adls.connection-string",
        "adls.credential",
        "adls.blob-storage-authority",
        "adls.dfs-storage-authority",
        "adls.blob-storage-scheme",
        "adls.dfs-storage-scheme",
    ),
    ("gs", "gcs"): ("gcs.service.host", "gcs.requester-pays"),
    ("hf",): ("hf.endpoint",),
}

# PyIceberg's fallbacks for S3 properties.
_S3_CLIENT_PROPERTIES = {
    "client.access-key-id": "s3.access-key-id",
    "client.secret-access-key": "s3.secret-access-key",
    "client.session-token": "s3.session-token",
    "client.region": "s3.region",
}

# FileIO property prefixes, by the URL schemes they configure.
_PROPERTY_SCHEMES: dict[str, tuple[str, ...]] = {
    "s3.": ("s3", "s3a", "s3n"),
    "client.": ("s3", "s3a", "s3n"),
    "adls.": _AZURE_SCHEMES,
    "gcs.": ("gs", "gcs"),
    "hf.": ("hf",),
}


def _storage_options(
    properties: Mapping[str, Any],
    location: str,
    user_storage_options: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """
    Object store options of a table at `location`.

    Its FileIO properties (e.g. vended credentials) with known object store
    equivalents, overridden by the user's storage options. Raises
    `NotImplementedError` as `_catalog_storage_options`.
    """
    storage_options = _catalog_storage_options(properties, location)
    if user_storage_options is not None:
        user_options = _user_storage_options(user_storage_options)
        # The user's credentials replace the catalog's as a whole: mixing them
        # (e.g. a profile with vended keys) is ambiguous, and rejected by the
        # credential provider.
        if any(_is_credential_key(k) for k in user_options):
            storage_options = {
                k: v
                for k, v in storage_options.items()
                if k not in _CATALOG_CREDENTIAL_KEYS
            }
        # User keys last, in their order: of two aliases, the later one wins.
        storage_options = {
            k: v for k, v in storage_options.items() if k not in user_options
        }
        storage_options.update(user_options)
    return storage_options


def _user_storage_options(user_storage_options: Mapping[str, Any]) -> dict[str, Any]:
    """The user's storage options as object store options."""
    from polars.io.iceberg._dataset import (
        _convert_iceberg_to_object_store_storage_options,
    )

    # Empty values are unset, as for the catalog's.
    return {
        k: v
        for k, v in _convert_iceberg_to_object_store_storage_options(
            dict(user_storage_options)
        ).items()
        if v not in ("", None)
    }


def _native_storage_options(
    table: pyiceberg.table.Table,
    user_storage_options: Mapping[str, Any] | None,
    source: str | None = None,
    properties: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """
    Object store options for Polars' own reads and writes of `table`'s files.

    As `_storage_options`, for files at the table's data path, or at `source`
    (a file to read) if that is on another backend. `properties` replace the table's
    FileIO properties if given. With FileIO properties that have no object store
    equivalent, the user's storage options alone.
    """
    location = _data_location(table)
    # Files on another backend (e.g. added from elsewhere) take its properties.
    if source is not None and _backend(source) != _backend(location):
        location = source
    try:
        return _storage_options(
            table.io.properties if properties is None else properties,
            location,
            user_storage_options,
        )
    except NotImplementedError as e:
        if verbose():
            eprint(f"{e}; using the user's storage options only")
        if user_storage_options is None:
            return None
        return _user_storage_options(user_storage_options)


def _catalog_storage_options(
    properties: Mapping[str, Any], location: str
) -> dict[str, Any]:
    """
    Object store options from a table's FileIO properties.

    Raises `NotImplementedError` for properties that change how storage is accessed
    but have no equivalent, so that PyIceberg plans the scan.
    """
    from polars.io.iceberg._dataset import (
        ICEBERG_TO_OBJECT_STORE_CONFIG_KEY_MAP,
        _convert_iceberg_property_value,
    )

    scheme = _url_scheme(location)
    # Empty values are unset, as in PyIceberg.
    properties = {
        k: v
        for k, v in properties.items()
        if v not in ("", None) and _configures(k, scheme)
    }
    for schemes, keys in _UNSUPPORTED_IO_PROPERTIES.items():
        if scheme in schemes and (
            unsupported := sorted(k for k in keys if k in properties)
        ):
            msg = f"iceberg: unsupported: FileIO properties: {unsupported}"
            raise NotImplementedError(msg)
    if scheme in ("s3", "s3a", "s3n"):
        if _property_is_true(properties, "s3.remote-signing-enabled"):
            msg = "iceberg: unsupported: S3 remote signing"
            raise NotImplementedError(msg)
        properties = {
            **{
                s3_key: properties[k]
                for k, s3_key in _S3_CLIENT_PROPERTIES.items()
                if k in properties
            },
            **properties,
        }
    properties = _account_sas_properties(properties, location)

    storage_options = {
        (key := ICEBERG_TO_OBJECT_STORE_CONFIG_KEY_MAP[k]): (
            _convert_iceberg_property_value(key, v)
        )
        for k, v in properties.items()
        if k in ICEBERG_TO_OBJECT_STORE_CONFIG_KEY_MAP
    }
    # Anonymous access.
    for schemes, anonymous_key, skip_signature_key in (
        (("s3", "s3a", "s3n"), "s3.anonymous", "aws_skip_signature"),
        (_AZURE_SCHEMES, "adls.anon", "azure_skip_signature"),
    ):
        if scheme in schemes and _property_is_true(properties, anonymous_key):
            storage_options[skip_signature_key] = "true"
    return storage_options


def _account_sas_properties(
    properties: Mapping[str, Any], location: str
) -> Mapping[str, Any]:
    """
    `properties` with the SAS token vended for `location`'s storage account.

    That is `adls.sas-token.<account host>`, given with its expiry under
    `adls.sas-token`. It replaces a token set there: PyIceberg sets one, of any
    account and without its expiry.
    """
    if _url_scheme(location) not in _AZURE_SCHEMES:
        return properties
    account = _azure_account(properties, location)
    for k, v in properties.items():
        host = k.removeprefix(f"{_ADLS_SAS_TOKEN}.")
        if host == k or v in ("", None) or host.split(".")[0].lower() != account:
            continue
        out = {**properties, _ADLS_SAS_TOKEN: v}
        if expiry := properties.get(f"{_ADLS_SAS_TOKEN}-expires-at-ms.{host}"):
            out[f"{_ADLS_SAS_TOKEN}-expires-at-ms"] = expiry
        return out
    return properties


def _azure_account(properties: Mapping[str, Any], location: str) -> str | None:
    """Storage account of an Azure `location`; None if it cannot be told."""
    from urllib.parse import urlparse

    # The URL's account is the one accessed. `az://container/...` has none.
    host = urlparse(location).hostname or ""
    name = host.split(".")[0] if "." in host else properties.get("adls.account-name")
    return str(name).lower() if name else None


def _data_location(table: pyiceberg.table.Table) -> str:
    """Where the table writes its data files: stable across scans, unlike a file."""
    path = table.properties.get("write.data.path") or f"{_table_location(table)}data"
    # Catalogs match credentials by prefix, which usually ends with a slash.
    return f"{path.rstrip('/')}/"


def _table_location(table: pyiceberg.table.Table) -> str:
    return f"{table.location().rstrip('/')}/"


def _url_scheme(location: str) -> str:
    return location.split("://", 1)[0].lower() if "://" in location else ""


def _backend(location: str) -> tuple[str, ...] | None:
    """The URL schemes of `location`'s backend, as in `_PROPERTY_SCHEMES`."""
    scheme = _url_scheme(location)
    return next((s for s in _PROPERTY_SCHEMES.values() if scheme in s), None)


def _configures(key: str, scheme: str) -> bool:
    """Whether FileIO property `key` applies to `scheme` (other backends' don't)."""
    return all(
        scheme in schemes
        for prefix, schemes in _PROPERTY_SCHEMES.items()
        if key.startswith(prefix)
    )


def _property_is_true(properties: Mapping[str, Any], key: str) -> bool:
    # As PyIceberg's `property_as_bool` (`strtobool`); invalid values are false.
    value = properties.get(key)
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("y", "yes", "t", "true", "on", "1")


def _row_filter_json(expr: pyiceberg.expressions.BooleanExpression) -> str:
    from pydantic_core import PydanticSerializationError

    try:
        return _balance_filter(expr).model_dump_json()
    except PydanticSerializationError as e:
        # E.g. exceeds Pydantic's recursion limit.
        msg = f"iceberg: unsupported: row filter: {e}"
        raise NotImplementedError(msg) from e


def _balance_filter(
    expr: pyiceberg.expressions.BooleanExpression,
) -> pyiceberg.expressions.BooleanExpression:
    """
    Rebalance chains of `And` / `Or`.

    Filters are converted from Polars as left-deep trees, whose JSON nesting
    exceeds the recursion limits of Pydantic and of JSON parsers.
    """
    from pyiceberg.expressions import And, Not, Or

    if isinstance(expr, Not):
        return Not(_balance_filter(expr.child))
    if not isinstance(expr, (And, Or)):
        return expr

    op = type(expr)
    operands = []
    stack: list[pyiceberg.expressions.BooleanExpression] = [expr]
    while stack:
        e = stack.pop()
        if type(e) is op:
            stack.extend((e.right, e.left))  # type: ignore[attr-defined]
        else:
            operands.append(_balance_filter(e))

    def build(
        operands: list[pyiceberg.expressions.BooleanExpression],
    ) -> pyiceberg.expressions.BooleanExpression:
        if len(operands) == 1:
            return operands[0]
        mid = len(operands) // 2
        return op(build(operands[:mid]), build(operands[mid:]))

    return build(operands)


def _plr() -> Any:
    import polars._plr as plr

    if not hasattr(plr, "_iceberg_plugin_scan"):
        msg = (
            f"{_package('polars')} was built without I/O plugin support "
            "(requires the 'cloud' and 'parquet' features)"
        )
        raise NotImplementedError(msg)

    return plr


def _plugin_capsule(supported_ids: list[str]) -> Any:
    """Capsule of the newest plugin ID shared by Polars and the installed plugin."""
    return _plugin_id_and_capsule(supported_ids)[1]


def _plugin_id_and_capsule(supported_ids: list[str]) -> tuple[str, Any]:
    """The newest plugin ID shared by Polars and the plugin, and its capsule."""
    plugin_id, module = _shared_plugin_id(supported_ids)
    return plugin_id, module._capsule(plugin_id)


def _shared_plugin_id(supported_ids: list[str]) -> tuple[str, Any]:
    """The newest plugin ID shared by Polars and the plugin, and the plugin's module."""
    try:
        import polars_iceberg
    except ModuleNotFoundError as e:
        msg = (
            f"Iceberg scan planning with the {PLUGIN_PACKAGE_NAME} plugin requires the "
            f"{PLUGIN_PACKAGE_NAME} package; install it with "
            f"`{_install_command(supported_ids)}`"
        )
        raise ModuleNotFoundError(msg) from e

    plugin_ids = tuple(getattr(polars_iceberg, "_polars_io_plugin_ids", ()))
    shared = [id for id in supported_ids if id in plugin_ids]

    if not shared:
        raise ComputeError(
            _incompatible_message(supported_ids, plugin_ids, polars_iceberg)
        )

    return max(shared, key=_id_version), polars_iceberg


# Object store keys of catalog-provided credentials
# (`_catalog_storage_options` values).
_CATALOG_CREDENTIAL_KEYS = frozenset(
    [
        "aws_access_key_id",
        "aws_secret_access_key",
        "aws_session_token",
        "azure_storage_account_key",
        "azure_storage_sas_key",
        "azure_storage_tenant_id",
        "azure_storage_client_id",
        "azure_storage_client_secret",
        "azure_storage_token",
        "bearer_token",
        "token",
        "aws_skip_signature",
        "azure_skip_signature",
    ]
)

# Storage option keys (without the `aws_` / `azure_storage_` / `azure_` / `google_`
# prefixes) of user-provided credentials, which replace the catalog's. Other keys
# configure the client or location.
_USER_CREDENTIAL_KEYS = frozenset(
    [
        "access_key_id",
        "secret_access_key",
        "session_token",
        "token",
        "bearer_token",
        "profile",
        "skip_signature",
        "role_arn",
        "role_session_name",
        "web_identity_token_file",
        "container_credentials_relative_uri",
        "container_credentials_full_uri",
        "container_authorization_token_file",
        "access_key",
        "account_key",
        "master_key",
        "sas_key",
        "sas_token",
        "client_id",
        "client_secret",
        "tenant_id",
        "authority_id",
        "federated_token_file",
        "msi_endpoint",
        "identity_endpoint",
        "fabric_session_token",
        "fabric_token_service_url",
        "credential_type",
        "use_emulator",
        "metadata_endpoint",
        "imdsv1_fallback",
        "msi_resource_id",
        "object_id",
        "use_azure_cli",
        "service_account",
        "service_account_key",
        "service_account_path",
        "application_credentials",
    ]
)


def _is_credential_key(key: str) -> bool:
    key = key.lower()
    for prefix in ("aws_", "azure_storage_", "azure_", "google_"):
        key = key.removeprefix(prefix)
    return key in _USER_CREDENTIAL_KEYS


def _id_version(id: str) -> int:
    """`N` of a plugin ID ending in `.v<N>`; -1 if it has another form."""
    _, _, version = id.rpartition(".v")
    return int(version) if version.isdigit() else -1


def _incompatible_message(
    supported_ids: list[str], plugin_ids: tuple[str, ...], module: Any
) -> str:
    plugin, host = _package(PLUGIN_PACKAGE_NAME, module), _package("polars")
    msg = (
        f"{plugin} is incompatible with {host}: the plugin provides plugin IDs "
        f"{list(plugin_ids)}, Polars supports {supported_ids}"
    )

    plugin_versions = [_id_version(id) for id in plugin_ids]
    if plugin_versions and min(plugin_versions) > max(map(_id_version, supported_ids)):
        return f"{msg}; upgrade polars, or install an older {PLUGIN_PACKAGE_NAME}"

    return (
        f"{msg}; upgrade {PLUGIN_PACKAGE_NAME} with `{_install_command(supported_ids)}`"
    )


def _install_command(supported_ids: list[str]) -> str:
    """Pip command installing a plugin providing an ID this Polars supports."""
    versions = [
        _MIN_PLUGIN_VERSION[id] for id in supported_ids if id in _MIN_PLUGIN_VERSION
    ]
    if not versions:
        return f"pip install --upgrade {PLUGIN_PACKAGE_NAME}"
    oldest = min(versions, key=lambda v: tuple(int(x) for x in v.split(".")))
    return f"pip install --upgrade '{PLUGIN_PACKAGE_NAME}>={oldest}'"


def _package(distribution: str, module: Any = None) -> str:
    """Pip requirement pinning an installed distribution, e.g. `polars==2.0.0rc2`."""
    import importlib.metadata

    try:
        version = importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        version = getattr(module, "__version__", None) or "<unknown>"
    return f"{distribution}=={version}"
