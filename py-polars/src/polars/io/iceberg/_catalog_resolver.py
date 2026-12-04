from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from polars._utils.logging import eprint, verbose
from polars._utils.various import qualified_type_name
from polars.exceptions import ComputeError

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import TypeAlias

    import pyiceberg.catalog

    from polars.io.iceberg._dataset import IcebergCatalogConfig

    IcebergCatalogResolver: TypeAlias = Callable[[str], "ResolvedCatalog"]


@dataclass(frozen=True)
class ResolvedCatalog:
    """
    What an Iceberg catalog resolver returns for a catalog name.

    A name can come to mean another catalog while a query runs, and each process
    that runs part of the query resolves the name again. `version` is any string
    that changes when the name's catalog does. The scan or sink that first resolves
    the name keeps it in the plan, and every later resolution fails if it gets
    another version, so a query never uses two catalogs for one name.

    `version` is `None` from a resolver that has no versions, as the default one.
    A plan that holds no version compares nothing.
    """

    catalog: pyiceberg.catalog.Catalog
    version: str | None = None


@dataclass(frozen=True)
class CatalogDescriptor:
    """
    How a query plan refers to a catalog that it resolves by name.

    `version` is that of the catalog the name first resolved to, see
    `ResolvedCatalog`. It is `None` until the plan has resolved the name, and stays
    `None` with a resolver that has no versions, as the default one.
    """

    name: str
    version: str | None = None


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


def check_catalog_name(name: str) -> str:
    if not name:
        msg = "Iceberg catalog name must not be empty"
        raise ValueError(msg)
    return name


def resolve_catalog(name: str) -> pyiceberg.catalog.Catalog:
    """Turn a catalog name into a PyIceberg catalog, with the current resolver."""
    return _resolve(name).catalog


def resolve_catalog_for_plan(descriptor: CatalogDescriptor) -> ResolvedCatalog:
    """
    Turn the catalog name that a plan holds into a PyIceberg catalog.

    Raises if the plan already holds another version than the name resolves to. A
    plan that does not specify a version gets the version that is returned.
    """
    name = descriptor.name
    resolved = _resolve(name)

    if descriptor.version is not None and resolved.version != descriptor.version:
        msg = (
            f"Iceberg catalog {name!r} changed while it was in use: it resolved to "
            f"version {resolved.version!r}, but the query was planned with version "
            f"{descriptor.version!r}"
        )
        raise ComputeError(msg)

    return resolved


def _resolve(name: str) -> ResolvedCatalog:
    import pyiceberg.catalog
    from pyiceberg.catalog.noop import NoopCatalog

    resolver = ICEBERG_CATALOG_RESOLVER

    if verbose():
        eprint(
            f"resolve_catalog: {name!r} with "
            f"{'the default' if resolver is None else 'an installed'} resolver"
        )

    if resolver is None:
        try:
            return ResolvedCatalog(pyiceberg.catalog.load_catalog(name))
        except Exception as error:
            msg = (
                f"failed to load Iceberg catalog {name!r} ({error = }). "
                "Configure it for PyIceberg (a .pyiceberg.yaml file or "
                "PYICEBERG_CATALOG__* environment variables)."
            )
            raise ComputeError(msg) from error

    # An installed resolver's errors are meant for the user as written; the note
    # says where they come from, as they may surface far from the scan.
    try:
        resolved = resolver(name)
    except Exception as error:
        error.add_note(f"raised by the Iceberg catalog resolver for catalog {name!r}")
        raise

    if not isinstance(resolved, ResolvedCatalog):
        msg = (
            f"the Iceberg catalog resolver returned {qualified_type_name(resolved)!r} "
            f"for catalog {name!r}; expected a ResolvedCatalog"
        )
        raise TypeError(msg)

    catalog, version = resolved.catalog, resolved.version

    if not isinstance(catalog, pyiceberg.catalog.Catalog):
        msg = (
            "the Iceberg catalog resolver returned a ResolvedCatalog with a "
            f"{qualified_type_name(catalog)!r} for catalog {name!r}; expected a "
            "PyIceberg catalog"
        )
        raise TypeError(msg)

    if isinstance(catalog, NoopCatalog):
        msg = (
            f"the Iceberg catalog resolver returned a NoopCatalog for catalog {name!r}"
        )
        raise TypeError(msg)

    if version is not None and not isinstance(version, str):
        msg = (
            "the Iceberg catalog resolver returned a ResolvedCatalog with a version "
            f"of type {qualified_type_name(version)!r} for catalog {name!r}; expected "
            "a str or None"
        )
        raise TypeError(msg)

    return resolved


def catalog_from(config: IcebergCatalogConfig | str) -> pyiceberg.catalog.Catalog:
    """A new catalog from its config, or by resolving its name."""
    if isinstance(config, str):
        return resolve_catalog(config)
    return config.class_(config.name, **config.properties)
