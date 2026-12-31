from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from polars._utils.logging import eprint, verbose
from polars._utils.various import qualified_type_name
from polars.exceptions import ComputeError

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import TypeAlias

    import pyiceberg.catalog

    from polars.io.iceberg._dataset import IcebergCatalogConfig

    IcebergCatalogResolver: TypeAlias = Callable[[str], pyiceberg.catalog.Catalog]
    IcebergRestResolver: TypeAlias = Callable[[str], "IcebergRestAddress | None"]


@dataclass(frozen=True)
class IcebergRestAddress:
    """
    Where to find an Iceberg REST catalog.

    Not public API: Polars Cloud gives these.

    `token` gives the bearer token of each request. It is called on a thread of its
    own, without the context variables of the query, and may block. It must not run a
    Polars query. A token that the catalog refuses is not asked for again, so it needs
    time left.

    An exception ends the query, with its type and message: they must hold no secrets.
    While a scan renews its storage credentials early, an exception is only logged
    (`POLARS_VERBOSE=1`), and ends the query once the old credentials have expired.
    """

    # Without `/v1`. Errors show its scheme, host and port only.
    uri: str = field(repr=False)
    token: Callable[[], str] | None = field(default=None, repr=False)
    # Whether errors show the messages of the server, if it refuses a request. Only for
    # a server whose messages hold no secrets: Polars does not find all of them.
    show_messages: bool = False


# `None`: PyIceberg loads all tables of named catalogs.
ICEBERG_REST_RESOLVER: IcebergRestResolver | None = None

# `None` is the default resolver, `pyiceberg.catalog.load_catalog(name)`.
ICEBERG_CATALOG_RESOLVER: IcebergCatalogResolver | None = None


def set_iceberg_catalog_resolver(resolver: IcebergCatalogResolver | None) -> None:
    """
    Set the function that turns an Iceberg catalog name into a catalog.

    Not public API: Polars Cloud installs one on its workers.

    A catalog name is resolved with the resolver set in the process that loads
    the table, which may be another process than the one that built the plan.
    That process may call it from several threads at once, and more than once
    for the same name; caching catalogs and refreshing their credentials is up to
    the resolver. `None` restores the default resolver.
    """
    global ICEBERG_CATALOG_RESOLVER

    if resolver is not None and not callable(resolver):
        msg = (
            "the Iceberg catalog resolver must be callable or None; found "
            f"{qualified_type_name(resolver)!r}"
        )
        raise TypeError(msg)

    ICEBERG_CATALOG_RESOLVER = resolver


def set_iceberg_rest_resolver(resolver: IcebergRestResolver | None) -> None:
    """
    Set the function that turns an Iceberg catalog name into the address to read from.

    Not public API: Polars Cloud installs one.

    Tables are then read without PyIceberg. Names for which it returns `None`, writes,
    and tables that only PyIceberg can read use the resolver of
    `set_iceberg_catalog_resolver`. Set both: for a name with an address, these raise
    without that resolver. `pyiceberg.catalog.load_catalog` as that resolver uses the
    config of PyIceberg.

    The process that loads a table, or renews its storage credentials, calls this: a
    worker renews with its own login, for as long as the scan runs. It must be cheap
    (no I/O): it is called from any thread, without the context variables of the query,
    and several times per query. Exceptions are treated as those of
    `IcebergRestAddress.token`.
    """
    global ICEBERG_REST_RESOLVER

    if resolver is not None and not callable(resolver):
        msg = (
            "the Iceberg REST resolver must be callable or None; found "
            f"{qualified_type_name(resolver)!r}"
        )
        raise TypeError(msg)

    ICEBERG_REST_RESOLVER = resolver


def rest_address(name: str) -> IcebergRestAddress | None:
    """The address of a catalog. `None` if PyIceberg loads its tables. No I/O."""
    resolver = ICEBERG_REST_RESOLVER
    if resolver is None:
        return None
    try:
        address = resolver(name)
    except Exception as error:
        msg = (
            f"the Iceberg REST resolver failed for catalog {name!r}: "
            f"{type(error).__name__}: {error}"
        )
        raise ComputeError(msg) from error
    if address is not None and not isinstance(address, IcebergRestAddress):
        msg = (
            f"the Iceberg REST resolver returned {qualified_type_name(address)!r} for "
            f"catalog {name!r}; expected an IcebergRestAddress or None"
        )
        raise TypeError(msg)
    return address


def check_catalog_name(name: str) -> str:
    if not name:
        msg = "Iceberg catalog name must not be empty"
        raise ValueError(msg)
    return name


def resolve_catalog(name: str) -> pyiceberg.catalog.Catalog:
    """Turn a catalog name into a PyIceberg catalog, with the current resolver."""
    resolver = ICEBERG_CATALOG_RESOLVER

    # The default resolver could find another catalog with this name.
    if resolver is None and rest_address(name) is not None:
        msg = (
            f"Iceberg catalog {name!r} has a REST address (set_iceberg_rest_resolver) "
            "but no PyIceberg catalog (set_iceberg_catalog_resolver), which writes, "
            "maintenance and some reads need"
        )
        raise ComputeError(msg)

    import pyiceberg.catalog
    from pyiceberg.catalog.noop import NoopCatalog

    if verbose():
        eprint(
            f"resolve_catalog: {name!r} with "
            f"{'the default' if resolver is None else 'an installed'} resolver"
        )

    if resolver is None:
        try:
            catalog = pyiceberg.catalog.load_catalog(name)
        except Exception as error:
            msg = (
                f"failed to load Iceberg catalog {name!r} ({error = }). "
                "Configure it for PyIceberg (a .pyiceberg.yaml file or "
                "PYICEBERG_CATALOG__* environment variables)."
            )
            raise ComputeError(msg) from error
    else:
        # An installed resolver's errors are meant for the user as written; the
        # note says where they come from, as they may surface far from the scan.
        try:
            catalog = resolver(name)
        except Exception as error:
            error.add_note(
                f"raised by the Iceberg catalog resolver for catalog {name!r}"
            )
            raise

    if not isinstance(catalog, pyiceberg.catalog.Catalog):
        msg = (
            f"the Iceberg catalog resolver returned {qualified_type_name(catalog)!r} "
            f"for catalog {name!r}; expected a PyIceberg catalog"
        )
        raise TypeError(msg)

    if isinstance(catalog, NoopCatalog):
        msg = (
            f"the Iceberg catalog resolver returned a NoopCatalog for catalog {name!r}"
        )
        raise TypeError(msg)

    return catalog


def catalog_from(config: IcebergCatalogConfig | str) -> pyiceberg.catalog.Catalog:
    """A new catalog from its config, or by resolving its name."""
    if isinstance(config, str):
        return resolve_catalog(config)
    return config.class_(config.name, **config.properties)
