from __future__ import annotations

import re
import sys
from typing import Any

from polars._cpu_check import get_runtime_repr
from polars._utils.polars_version import get_polars_build_commit, get_polars_version
from polars.meta.index_type import get_index_type


def show_versions() -> None:
    """
    Print out the version of Polars and its optional dependencies.

    Examples
    --------
    >>> pl.show_versions()  # doctest: +SKIP
    --------Version info---------
    Polars:               0.20.22
    Build:                a1b2c3d4e5f
    Index type:           UInt32
    Platform:             macOS-14.4.1-arm64-arm-64bit
    Python:               3.11.8 (main, Feb  6 2024, 21:21:21) [Clang 15.0.0 (clang-1500.1.0.2.5)]
    LTS CPU:              False
    ----Optional dependencies----
    adbc_driver_manager:  0.11.0
    altair:               5.4.0
    cloudpickle:          3.0.0
    connectorx:           0.3.2
    deltalake:            0.17.1
    fastexcel:            0.10.4
    fsspec:               2023.12.2
    gevent:               24.2.1
    matplotlib:           3.8.4
    numpy:                1.26.4
    openpyxl:             3.1.2
    pandas:               2.2.2
    pyarrow:              16.0.0
    pydantic:             2.7.1
    pyiceberg:            0.7.1
    sqlalchemy:           2.0.29
    sqlglot:              30.24.0
    torch:                2.2.2
    xlsx2csv:             0.8.2
    xlsxwriter:           3.2.0
    <BLANKLINE>
    ------Database drivers-------
    ADBC:                 postgresql 1.12.0 (pip), sqlite 1.12.0 (dbc)
    Python:               psycopg 3.3.6, sqlite3 3.46.1
    """  # noqa: W505
    # Note: we import 'platform' here (rather than at the top of the
    # module) as a micro-optimization for polars' initial import
    import platform

    deps = _get_dependency_list()
    core_properties = (
        "Polars",
        "Build",
        "Index type",
        "Platform",
        "Python",
        "Runtime",
    )
    keylen = max(len(x) for x in [*core_properties, "Azure CLI", *deps]) + 1

    print("--------Version info---------")
    print(f"{'Polars:':{keylen}s} {get_polars_version()}")
    print(f"{'Build:':{keylen}s} {get_polars_build_commit()}")
    print(f"{'Index type:':{keylen}s} {get_index_type()}")
    print(f"{'Platform:':{keylen}s} {platform.platform()}")
    print(f"{'Python:':{keylen}s} {sys.version}")
    print(f"{'Runtime:':{keylen}s} {get_runtime_repr()}")

    print("\n----Optional dependencies----")

    from polars.io.cloud.credential_provider import CredentialProviderAzure

    print(f"{'Azure CLI':{keylen}s} ", end="", flush=True)
    print(CredentialProviderAzure._azcli_version() or "<not installed>")

    for name in deps:
        print(f"{name:{keylen}s} ", end="", flush=True)
        print(_get_dependency_version(name))

    adbc, python = _get_database_drivers()
    print("\n------Database drivers-------")
    print(f"{'ADBC:':{keylen}s} {adbc}")
    print(f"{'Python:':{keylen}s} {python}")


def _get_database_drivers() -> tuple[str, str]:
    """
    The drivers `scan_database` finds on this machine: ADBC and Python DB-API modules.

    ConnectorX and SQLAlchemy are listed with the optional dependencies. Heavy
    modules (SQLAlchemy, pyarrow, the DB-API drivers of server databases) are not
    imported to find them; `sqlite3`, the ADBC driver packages and a dotted driver
    name's parent package (`mysql` of `mysql.connector`) may be.
    """
    try:
        from polars_database import driver_statuses

        # (dialect, backend, available, version, location, install)
        rows: Any = driver_statuses(None)
    except Exception:
        return "<unavailable>", "<unavailable>"
    adbc: dict[str, str] = {}
    python: dict[str, str] = {}
    for _dialect, backend, available, version, location, _install in rows:
        if not available:
            continue
        kind, _, name = backend.partition(":")
        if kind == "adbc":
            # where it was found: a pip package, or a manifest (`dbc install`)
            source = "dbc" if (location or "").endswith(".toml") else "pip"
            adbc[name] = f"{name} {version or '?'} ({source})"
        elif kind in ("python", "odbc"):
            python[name] = f"{name} {version}" if version else name
    return (
        ", ".join(adbc[k] for k in sorted(adbc)) or "<none>",
        ", ".join(python[k] for k in sorted(python)) or "<none>",
    )


# Distribution names of the dependencies that differ from their import name
# and have no `__version__`.
_DISTRIBUTION_NAMES = {"geopolars": "polars-geo"}


# See the list of dependencies in pyproject.toml.
def _get_dependency_list() -> list[str]:
    return [
        "adbc_driver_manager",
        "altair",
        "azure.identity",
        "boto3",
        "cloudpickle",
        "connectorx",
        "deltalake",
        "fastexcel",
        "fsspec",
        "geopolars",
        "gevent",
        "google.auth",
        "great_tables",
        "matplotlib",
        "numpy",
        "openpyxl",
        "pandas",
        "polars_cloud",
        "polars_database",
        "polars_iceberg",
        "polars_nanook",
        "pyarrow",
        "pydantic",
        "pyiceberg",
        "sqlalchemy",
        "sqlglot",
        "torch",
        "xlsx2csv",
        "xlsxwriter",
    ]


def _get_dependency_version(dep_name: str) -> str:
    # note: we import 'importlib' inside the function as an
    # optimisation for initial polars module import
    import importlib
    import importlib.metadata

    try:
        module = importlib.import_module(dep_name)
    except ImportError:
        return "<not installed>"

    # TODO: At the time of writing, polars_nanook (formerly polars_cloud) fails to
    # parse version numbers that contain alpha or rc versions, and crashes. However,
    # polars_nanook will always pin to a specific polars-oss version anyway, so for
    # now we ignore this error.
    except RuntimeError as e:
        if dep_name in ("polars_cloud", "polars_nanook") and re.match(
            r"^Unsupported version of polars: 2.0.0rc\d+$", e.args[0]
        ):
            return "<runtime error>"
        else:
            raise

    if hasattr(module, "__version__"):
        module_version = module.__version__
    else:
        try:  # pragma: no cover
            distribution = _DISTRIBUTION_NAMES.get(dep_name, dep_name)
            module_version = importlib.metadata.version(distribution)
        except Exception:
            return "<invalid install>"

    return module_version
