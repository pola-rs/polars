from __future__ import annotations

import io
import json
import os
import pickle
import subprocess
import sys
import textwrap
import traceback
import warnings
from typing import TYPE_CHECKING, Any

import pytest

import polars as pl
from polars.exceptions import ComputeError
from polars.testing import assert_frame_equal

pytest.importorskip("pyiceberg.catalog.sql")

import pyarrow as pa
import pyiceberg.catalog
from pyiceberg.catalog.noop import NoopCatalog
from pyiceberg.catalog.rest import RestCatalog
from pyiceberg.catalog.sql import SqlCatalog

from polars.io.iceberg import _catalog_resolver
from polars.io.iceberg._cache import get_metadata_file_cache
from polars.io.iceberg._catalog_resolver import (
    IcebergRestAddress,
    check_catalog_name,
    resolve_catalog,
    set_iceberg_catalog_resolver,
    set_iceberg_rest_resolver,
)
from polars.io.iceberg._dataset import IcebergCatalogTableDescriptor, table_reads
from polars.io.iceberg._plugin import why_pyiceberg_loads
from polars.io.iceberg._sink import IcebergSinkState
from tests.unit.io.cloud.conftest import s3  # noqa: F401
from tests.unit.io.conftest import (
    failing_catalog_resolver,
    recording_catalog_resolver,
)
from tests.unit.io.iceberg_rest import (
    FAR,
    SECRET,
    kv,
    on_s3,
    only_rest_server,
    vended,
)
from tests.unit.io.test_iceberg import new_iceberg_scan_resolver

pytestmark = [
    pytest.mark.write_disk,
    pytest.mark.usefixtures("reset_iceberg_catalog_resolver"),
]

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from pyiceberg.catalog import Catalog

    from tests.conftest import PlMonkeyPatch
    from tests.unit.io.cloud.conftest import CountingS3
    from tests.unit.io.iceberg_rest import RestServer


@pytest.fixture(autouse=True)
def sqlcatalog_uses_null_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    # the default pool keeps sqlite connections open past the test (ResourceWarning)
    import pyiceberg.catalog.sql as pyiceberg_sql
    from sqlalchemy.pool import NullPool

    create_engine = pyiceberg_sql.create_engine  # type: ignore[attr-defined]
    monkeypatch.setattr(
        pyiceberg_sql,
        "create_engine",
        lambda url, **kwargs: create_engine(url, **{**kwargs, "poolclass": NullPool}),
    )


def new_catalog(tmp_path: Path, name: str, df: pl.DataFrame) -> SqlCatalog:
    path = tmp_path / name
    path.mkdir()
    catalog = SqlCatalog(
        name, uri=f"sqlite:///{path / 'catalog.db'}", warehouse=f"file://{path}"
    )
    catalog.create_namespace("ns")
    table = catalog.create_table(("ns", "t"), schema=df.to_arrow().schema)
    df.write_iceberg(table, mode="append")
    return catalog


@pytest.fixture
def sales(tmp_path: Path) -> SqlCatalog:
    return new_catalog(tmp_path, "sales", pl.DataFrame({"a": [1, 2]}))


def test_set_resolver_rejects_non_callable() -> None:
    set_iceberg_catalog_resolver(failing_catalog_resolver)

    with pytest.raises(TypeError, match="must be callable or None; found 'dict'"):
        set_iceberg_catalog_resolver({"sales": None})  # type: ignore[arg-type]
    assert _catalog_resolver.ICEBERG_CATALOG_RESOLVER is failing_catalog_resolver


def test_resolve_catalog_uses_installed_resolver(sales: SqlCatalog) -> None:
    resolver, names = recording_catalog_resolver(sales)
    set_iceberg_catalog_resolver(resolver)

    assert resolve_catalog("sales") is sales
    assert names == ["sales"]


def test_resolver_none_restores_default(
    sales: SqlCatalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded: list[str] = []

    def load_catalog(name: str, **_: Any) -> Catalog:
        loaded.append(name)
        return sales

    monkeypatch.setattr(pyiceberg.catalog, "load_catalog", load_catalog)
    set_iceberg_catalog_resolver(failing_catalog_resolver)
    set_iceberg_catalog_resolver(None)

    assert resolve_catalog("sales") is sales
    assert loaded == ["sales"]


@pytest.mark.slow
def test_default_resolver_reads_pyiceberg_env(sales: SqlCatalog) -> None:
    # PyIceberg reads its environment when it is imported, so in a new process.
    env = {
        **os.environ,
        "PYICEBERG_CATALOG__SALES__TYPE": "sql",
        "PYICEBERG_CATALOG__SALES__URI": sales.properties["uri"],
        "PYICEBERG_CATALOG__SALES__WAREHOUSE": sales.properties["warehouse"],
    }
    script = (
        "from polars.io.iceberg._catalog_resolver import resolve_catalog\n"
        "table = resolve_catalog('sales').load_table('ns.t')\n"
        "print(table.scan().to_arrow().num_rows)\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "2"


def test_default_resolver_failure_is_compute_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def load_catalog(name: str, **_: Any) -> Catalog:
        msg = "boom"
        raise ValueError(msg)

    monkeypatch.setattr(pyiceberg.catalog, "load_catalog", load_catalog)

    with pytest.raises(
        ComputeError, match="failed to load Iceberg catalog 'sales'"
    ) as excinfo:
        resolve_catalog("sales")
    assert isinstance(excinfo.value.__cause__, ValueError)


def test_resolver_error_passes_through() -> None:
    def resolver(name: str) -> Catalog:
        msg = "not connected"
        raise ComputeError(msg)

    set_iceberg_catalog_resolver(resolver)

    # pytest matches against the message and its notes, so check each apart.
    with pytest.raises(ComputeError, match="not connected") as excinfo:
        resolve_catalog("sales")
    assert str(excinfo.value) == "not connected"
    assert excinfo.value.__notes__ == [
        "raised by the Iceberg catalog resolver for catalog 'sales'"
    ]


def test_resolver_error_names_the_catalog() -> None:
    # A mapping's `__getitem__` raises a KeyError naming only the key.
    catalogs: dict[str, Catalog] = {}
    set_iceberg_catalog_resolver(catalogs.__getitem__)

    with pytest.raises(KeyError) as excinfo:
        resolve_catalog("sale")
    assert excinfo.value.__notes__ == [
        "raised by the Iceberg catalog resolver for catalog 'sale'"
    ]


def test_resolver_returning_non_catalog_is_type_error() -> None:
    set_iceberg_catalog_resolver(lambda _: object())  # type: ignore[arg-type, return-value]

    with pytest.raises(TypeError, match="returned 'object' for catalog 'sales'"):
        resolve_catalog("sales")


def test_resolver_returning_noop_catalog_is_type_error() -> None:
    set_iceberg_catalog_resolver(lambda _: NoopCatalog("x"))

    with pytest.raises(TypeError, match="NoopCatalog for catalog 'sales'"):
        resolve_catalog("sales")


def test_check_catalog_name_rejects_empty() -> None:
    assert check_catalog_name("sales") == "sales"
    with pytest.raises(ValueError, match="must not be empty"):
        check_catalog_name("")


@pytest.fixture
def _pyiceberg_planner(monkeypatch: pytest.MonkeyPatch) -> None:
    # Results must not depend on whether `polars_iceberg` is installed.
    monkeypatch.setenv("POLARS_ICEBERG_PLANNER", "pyiceberg")


@pytest.mark.usefixtures("_pyiceberg_planner")
def test_scan_does_not_resolve_at_build() -> None:
    set_iceberg_catalog_resolver(failing_catalog_resolver)

    assert isinstance(pl.scan_iceberg("ns.t", catalog="sales"), pl.LazyFrame)


@pytest.mark.usefixtures("_pyiceberg_planner")
def test_scan_resolves_at_collect(sales: SqlCatalog) -> None:
    resolver, names = recording_catalog_resolver(sales)
    set_iceberg_catalog_resolver(resolver)

    df = pl.scan_iceberg("ns.t", catalog="sales").collect()

    assert_frame_equal(df, pl.DataFrame({"a": [1, 2]}))
    assert names == ["sales"]


@pytest.mark.usefixtures("_pyiceberg_planner")
def test_scan_serializes_only_the_name(sales: SqlCatalog) -> None:
    set_iceberg_catalog_resolver(failing_catalog_resolver)
    data = pl.scan_iceberg("ns.t", catalog="sales").serialize()

    assert b"sales" in data
    assert b"sqlite" not in data
    assert b"SqlCatalog" not in data

    resolver, names = recording_catalog_resolver(sales)
    set_iceberg_catalog_resolver(resolver)
    df = pl.LazyFrame.deserialize(io.BytesIO(data)).collect()

    assert_frame_equal(df, pl.DataFrame({"a": [1, 2]}))
    assert names == ["sales"]


@pytest.mark.usefixtures("_pyiceberg_planner")
def test_scan_uses_resolver_active_at_collect(sales: SqlCatalog) -> None:
    set_iceberg_catalog_resolver(failing_catalog_resolver)
    lf = pl.scan_iceberg("ns.t", catalog="sales")

    resolver, names = recording_catalog_resolver(sales)
    set_iceberg_catalog_resolver(resolver)

    assert_frame_equal(lf.collect(), pl.DataFrame({"a": [1, 2]}))
    assert names == ["sales"]


@pytest.mark.usefixtures("_pyiceberg_planner")
def test_scan_two_named_catalogs_in_one_query(
    sales: SqlCatalog, tmp_path: Path
) -> None:
    east = new_catalog(tmp_path, "east", pl.DataFrame({"a": [3]}))
    catalogs = {"sales": sales, "east": east}
    names: list[str] = []

    def resolver(name: str) -> Catalog:
        names.append(name)
        return catalogs[name]

    set_iceberg_catalog_resolver(resolver)
    df = pl.concat(
        [
            pl.scan_iceberg("ns.t", catalog="sales"),
            pl.scan_iceberg("ns.t", catalog="east"),
        ]
    ).collect()

    assert_frame_equal(df.sort("a"), pl.DataFrame({"a": [1, 2, 3]}))
    assert set(names) == {"sales", "east"}


@pytest.mark.usefixtures("_pyiceberg_planner")
@pytest.mark.parametrize(
    "load",
    [pl.LazyFrame.collect_schema, pl.LazyFrame.explain, pl.LazyFrame.collect],
    ids=["collect_schema", "explain", "collect"],
)
def test_scan_serializes_only_the_name_after_loading_the_table(
    sales: SqlCatalog, load: Callable[[pl.LazyFrame], Any]
) -> None:
    resolver, names = recording_catalog_resolver(sales)
    set_iceberg_catalog_resolver(resolver)
    lf = pl.scan_iceberg("ns.t", catalog="sales")
    load(lf)
    assert names == ["sales"]

    # The table loaded here is not pinned: no metadata path replaces the name.
    data = lf.serialize()
    assert b"metadata.json" not in data
    assert b"sqlite" not in data

    resolver, names = recording_catalog_resolver(sales)
    set_iceberg_catalog_resolver(resolver)
    df = pl.LazyFrame.deserialize(io.BytesIO(data)).collect()

    assert_frame_equal(df, pl.DataFrame({"a": [1, 2]}))
    assert names == ["sales"]


def test_scan_empty_catalog_name() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        pl.scan_iceberg("ns.t", catalog="")


def test_scan_catalog_name_with_static_path(sales: SqlCatalog) -> None:
    metadata_location = sales.load_table("ns.t").metadata_location

    with pytest.raises(TypeError, match="requires a table identifier"):
        pl.scan_iceberg(metadata_location, catalog="sales")


def test_scan_catalog_name_with_table_source(sales: SqlCatalog) -> None:
    with pytest.raises(TypeError, match="requires a table identifier"):
        pl.scan_iceberg(sales.load_table("ns.t"), catalog="sales")


def table_rows(catalog: SqlCatalog) -> pl.DataFrame:
    return pl.scan_iceberg(catalog.load_table("ns.t")).collect().sort("a")


def test_sink_state_does_not_resolve_at_build() -> None:
    set_iceberg_catalog_resolver(failing_catalog_resolver)

    state = IcebergSinkState.new("ns.t", mode="append", catalog="sales")

    assert isinstance(state.attach_sink(pl.LazyFrame({"a": [3]})), pl.LazyFrame)


@pytest.mark.usefixtures("_pyiceberg_planner")
def test_sink_iceberg_appends_through_resolver(sales: SqlCatalog) -> None:
    resolver, names = recording_catalog_resolver(sales)
    set_iceberg_catalog_resolver(resolver)

    pl.LazyFrame({"a": [3]}).sink_iceberg("ns.t", mode="append", catalog="sales")

    assert_frame_equal(table_rows(sales), pl.DataFrame({"a": [1, 2, 3]}))
    assert "sales" in names


@pytest.mark.usefixtures("_pyiceberg_planner")
def test_sink_plan_serializes_only_the_name(sales: SqlCatalog) -> None:
    set_iceberg_catalog_resolver(failing_catalog_resolver)
    state = IcebergSinkState.new("ns.t", mode="append", catalog="sales")
    data = state.attach_sink(pl.LazyFrame({"a": [3]})).serialize()

    assert b"sales" in data
    assert b"sqlite" not in data
    assert b"SqlCatalog" not in data

    resolver, names = recording_catalog_resolver(sales)
    set_iceberg_catalog_resolver(resolver)
    pl.LazyFrame.deserialize(io.BytesIO(data)).collect()

    assert_frame_equal(table_rows(sales), pl.DataFrame({"a": [1, 2, 3]}))
    assert names


@pytest.mark.usefixtures("_pyiceberg_planner")
def test_sink_surfaces_resolver_error_after_deserialize(sales: SqlCatalog) -> None:
    set_iceberg_catalog_resolver(failing_catalog_resolver)
    state = IcebergSinkState.new("ns.t", mode="append", catalog="sales")
    data = state.attach_sink(pl.LazyFrame({"a": [3]})).serialize()

    def refusing(name: str) -> Catalog:
        msg = "can only be resolved while planning"
        raise ComputeError(msg)

    set_iceberg_catalog_resolver(refusing)

    with pytest.raises(
        ComputeError, match="can only be resolved while planning"
    ) as excinfo:
        pl.LazyFrame.deserialize(io.BytesIO(data)).collect()
    assert str(excinfo.value) == "can only be resolved while planning"
    assert excinfo.value.__notes__ == [
        "raised by the Iceberg catalog resolver for catalog 'sales'"
    ]
    assert_frame_equal(table_rows(sales), pl.DataFrame({"a": [1, 2]}))


def test_sink_state_for_catalog_name_does_not_warn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # `sink_iceberg` is unstable as a whole and warns so itself.
    monkeypatch.setenv("POLARS_WARN_UNSTABLE", "1")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        IcebergSinkState.new("ns.t", mode="append", catalog="sales")


@pytest.mark.parametrize(
    "field", ["py_catalog_class_module", "py_catalog_class_qualname"]
)
def test_sink_state_rejects_half_set_catalog_class(field: str) -> None:
    set_iceberg_catalog_resolver(failing_catalog_resolver)
    state = IcebergSinkState.new("ns.t", mode="append", catalog="sales")
    setattr(state, field, "SqlCatalog")

    with pytest.raises(ValueError, match="must both be set, or both be None"):
        state.table()


def test_sink_catalog_name_with_table_target(sales: SqlCatalog) -> None:
    with pytest.raises(TypeError, match="requires a table identifier"):
        IcebergSinkState.new(sales.load_table("ns.t"), catalog="sales")


def test_sink_empty_catalog_name() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        IcebergSinkState.new("ns.t", catalog="")


@pytest.mark.usefixtures("_pyiceberg_planner")
def test_sink_state_resolves_again_after_pickling(sales: SqlCatalog) -> None:
    # What a commit task in another process receives: the state after planning.
    resolver, _ = recording_catalog_resolver(sales)
    set_iceberg_catalog_resolver(resolver)
    state = IcebergSinkState.new("ns.t", mode="append", catalog="sales")
    state._attach_resolved_sink(pl.LazyFrame({"a": [3]})._ldf)
    data = pickle.dumps(state)

    assert b"sqlite" not in data
    assert b"SqlCatalog" not in data

    resolver, names = recording_catalog_resolver(sales)
    set_iceberg_catalog_resolver(resolver)
    pickle.loads(data).table()
    assert names == ["sales"]

    def refusing(name: str) -> Catalog:
        msg = "can only be resolved while planning"
        raise ComputeError(msg)

    set_iceberg_catalog_resolver(refusing)
    with pytest.raises(
        ComputeError, match="can only be resolved while planning"
    ) as excinfo:
        pickle.loads(data).commit([])
    assert str(excinfo.value) == "can only be resolved while planning"
    assert excinfo.value.__notes__ == [
        "raised by the Iceberg catalog resolver for catalog 'sales'"
    ]


# Names with a REST address, of which the tables are read without PyIceberg.

needs_plugin = pytest.mark.skipif(
    why_pyiceberg_loads() is not None, reason="no plugin that loads tables"
)
T = "namespaces/ns/tables/t"
NO_PYICEBERG = """
import sys

class Block:
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in ("pyiceberg", "pyarrow"):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)

sys.meta_path.insert(0, Block())
import io
import pickle
import time
import urllib.request

import polars as pl
from polars.io.iceberg._catalog_resolver import (
    IcebergRestAddress, set_iceberg_rest_resolver
)
"""


@pytest.fixture
def server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[RestServer]:
    with only_rest_server(tmp_path, monkeypatch) as server:
        yield server


def run_without_pyiceberg(code: str, *args: object, **env: str) -> None:
    script = NO_PYICEBERG + textwrap.dedent(code)
    command = [sys.executable, "-c", script, *map(str, args)]
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=120, env={**os.environ, **env}
    )
    assert result.returncode == 0, result.stderr


def use_rest(server: RestServer, **kwargs: Any) -> None:
    """Read from `server` by any name. `ns.t` is loaded by PyIceberg if it must be."""
    set_iceberg_catalog_resolver(lambda _: server.catalog)
    set_iceberg_rest_resolver(lambda _: IcebergRestAddress(server.uri, **kwargs))


@needs_plugin
def test_rest_without_pyiceberg(server: RestServer, tmp_path: Path) -> None:
    tbl = server.create(["ns", "t"], kv([1, 2]))
    first = tbl.current_snapshot().snapshot_id
    tbl.append(kv([3]))
    path = tmp_path / "plan"
    path.write_bytes(pl.scan_iceberg("ns.t", catalog="sales").serialize())

    run_without_pyiceberg(
        """
        uri, first, path = sys.argv[1:]
        set_iceberg_rest_resolver(lambda _: IcebergRestAddress(uri))

        lf = pl.scan_iceberg("ns.t", catalog="sales")
        assert lf.collect_schema() == {"k": pl.Int64}
        assert sorted(lf.collect()["k"]) == [1, 2, 3]
        assert lf.filter(pl.col("k") > 2).collect().rows() == [(3,)]
        old = pl.scan_iceberg("ns.t", catalog="sales", snapshot_id=int(first))
        assert sorted(old.collect()["k"]) == [1, 2]
        with open(path, "rb") as f:
            assert pl.LazyFrame.deserialize(f).collect().height == 3

        ctx = pl.SQLContext().register_catalog("sales")
        sql = "SELECT count(*) AS n FROM sales.ns.t"
        assert ctx.execute(sql, eager=True).item() == 3
        ctx._catalog_scans(sql, probes={})
        # `None`: left to PyIceberg.
        set_iceberg_rest_resolver(lambda _: None)
        try:
            pl.scan_iceberg("ns.t", catalog="sales").collect()
        except ModuleNotFoundError as e:
            assert "No module named 'pyiceberg" in str(e), e
        else:
            raise AssertionError
        """,
        server.uri,
        first,
        path,
    )

    # A statement asks once.
    use_rest(server)
    server.take_log()
    ctx = pl.SQLContext().register_catalog("sales")
    df = ctx.execute(
        f"""
        SELECT a.k FROM sales.ns.t a
        LEFT JOIN sales.ns.t FOR VERSION AS OF {first} b ON a.k = b.k
        WHERE b.k IS NULL
        """,
        eager=True,
    )
    assert df.rows() == [(3,)]
    assert server.take_log() == ["config", T]


@needs_plugin
def test_rest_credentials_in_another_process(
    server: RestServer,
    s3: CountingS3,  # noqa: F811
    tmp_path: Path,
) -> None:
    used = on_s3(server, s3)
    tbl = server.create(["ns", "t"], kv([0]))
    n_files = 12
    for i in range(1, n_files):
        tbl.append(kv([i]))
    server.config["overrides"] = {"s3.endpoint": s3.endpoint}
    use_rest(server)
    region = {"client.region": "us-east-1"}

    def plan(key: str, expiry: str) -> Path:
        """A scan of files with their credentials, as a scheduler sends it."""
        server.table = {"config": {**vended(key, "", expiry)["config"], **region}}
        table = IcebergCatalogTableDescriptor(
            table_identifier="ns.t", catalog_config="sales"
        )
        scan = new_iceberg_scan_resolver(table).to_dataset_scan()
        assert scan is not None
        path = tmp_path / key
        path.write_bytes(scan[0].serialize())
        return path

    n_cached = len(get_metadata_file_cache().plugin_cache())
    valid = plan("valid", FAR)
    expired, not_renewed = plan("expired", "1000"), plan("not_renewed", "1000")
    assert len(get_metadata_file_cache().plugin_cache()) == n_cached

    # What a renewal gives.
    server.table = {"config": {**vended("table", "", FAR)["config"], **region}}
    server.take_log()
    server.logins.clear()
    used.clear()
    run_without_pyiceberg(
        """
        uri, valid, expired, not_renewed = sys.argv[1:]

        def collect(path):
            with open(path, "rb") as f:
                # As a worker that sends the scan on.
                data = pl.LazyFrame.deserialize(f).serialize()
            return sorted(pl.LazyFrame.deserialize(io.BytesIO(data)).collect()["k"])

        # Without a request.
        assert collect(valid) == list(range(12))

        class Refused(Exception):
            def __str__(self):
                # Also uses the storage that is being renewed.
                lf.serialize()
                return "log in again"

        def refuse(*_):
            raise Refused

        for resolver, failed in (
            (refuse, "REST resolver failed for"),
            (lambda _: IcebergRestAddress(uri, refuse), "token function of"),
        ):
            set_iceberg_rest_resolver(resolver)
            with open(expired, "rb") as f:
                lf = pl.LazyFrame.deserialize(f)
            try:
                lf.collect()
            except Exception as e:
                assert failed + " catalog 'sales'" in str(e), e
                assert "Refused: log in again" in str(e), e
            else:
                raise AssertionError
        set_iceberg_rest_resolver(None)
        try:
            collect(not_renewed)
        except Exception as e:
            assert "no address for the Iceberg catalog 'sales'" in str(e), e
            assert "s3cr3t" not in str(e)
        else:
            raise AssertionError

        def token():
            # As a login that is refreshed. It does not block the other requests.
            urllib.request.urlopen(uri + "/v1/config").read()
            time.sleep(0.1)
            return "tok"

        set_iceberg_rest_resolver(lambda _: IcebergRestAddress(uri, token))
        assert collect(expired) == list(range(12))
        """,
        server.uri,
        valid,
        expired,
        not_renewed,
    )
    assert set(used) == {"valid", "table"}
    # One renewal for all files, with a token for each request.
    assert server.take_log() == ["config", "config", "config", T]
    assert server.logins == [None, "Bearer tok"] * 2


@needs_plugin
def test_rest_without_credentials(
    server: RestServer,
    s3: CountingS3,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    used = on_s3(server, s3)
    server.create(["ns", "t"], kv([1]))
    # The location of the table tells which environment variables count.
    server.table = {"metadata-location": None}
    # Not the login of an earlier test.
    monkeypatch.setenv("POLARS_CREDENTIAL_PROVIDER_BUILDER_CACHE_SIZE", "0")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "env")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "x")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("AWS_ENDPOINT_URL", s3.endpoint)
    monkeypatch.setenv("AWS_ALLOW_HTTP", "true")
    use_rest(server)
    monkeypatch.setenv("POLARS_ICEBERG_PLANNER", "plugin")
    lf = pl.scan_iceberg("ns.t", catalog="sales")
    assert lf.collect().rows() == [(1,)]
    assert set(used) == {"env"}

    # What only PyIceberg uses is not left out.
    for config, refusal in (
        ({"s3.session-token": SECRET}, "no storage credentials that Polars can use"),
        ({"s3.region": "us-east-1"}, "storage settings of the catalog.*aws_region"),
    ):
        server.table = {"config": config}
        monkeypatch.setenv("POLARS_ICEBERG_PLANNER", "plugin")
        lf = pl.scan_iceberg("ns.t", catalog="sales")
        with pytest.raises(NotImplementedError, match=refusal):
            lf.collect()
        monkeypatch.delenv("POLARS_ICEBERG_PLANNER")
        lf = pl.scan_iceberg("ns.t", catalog="sales")
        assert lf.collect().rows() == [(1,)]


@needs_plugin
def test_rest_hugging_face_token_stays(
    server: RestServer, plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setenv("HF_TOKEN", SECRET)
    tbl = server.create(["ns", "t"], kv([1]))
    metadata = json.loads(tbl.io.new_input(tbl.metadata_location).open().read())
    metadata["location"] = "hf://datasets/a/b"
    for snapshot in metadata["snapshots"]:
        snapshot["manifest-list"] = f"{server.origin}/list.avro"
    server.table = {"metadata": metadata}
    server.on_request = lambda uri: (404, {}, "") if "list.avro" in uri else None
    use_rest(server)
    with pytest.raises(FileNotFoundError):
        pl.scan_iceberg("ns.t", catalog="sales").collect()
    assert any("list.avro" in uri for uri in server.log)
    assert set(server.logins) == {None}


@needs_plugin
def test_rest_token_with_one_thread(server: RestServer) -> None:
    server.create(["ns", "t"], kv([1]))
    run_without_pyiceberg(
        """
        uri = sys.argv[1]

        def token():
            # As a login that is refreshed.
            urllib.request.urlopen(uri + "/v1/config").read()
            return "tok"

        def fail():
            raise PermissionError("log in again")

        def scan():
            return pl.scan_iceberg("ns.t", catalog="sales")

        # The in-memory engine needs more than one blocking thread for a scan.
        def collect(lf):
            return lf.collect(engine="streaming")

        set_iceberg_rest_resolver(lambda _: IcebergRestAddress(uri, token))
        assert scan().collect_schema() == {"k": pl.Int64}
        assert collect(scan()).rows() == [(1,)]
        dfs = pl.collect_all([scan() for _ in range(8)], engine="streaming")
        assert [df.rows() for df in dfs] == [[(1,)]] * 8

        set_iceberg_rest_resolver(lambda _: IcebergRestAddress(uri, fail))
        for run in (pl.LazyFrame.collect_schema, collect):
            try:
                run(scan())
            except pl.exceptions.ComputeError as e:
                assert "PermissionError: log in again" in str(e), e
            else:
                raise AssertionError
        """,
        server.uri,
        POLARS_MAX_THREADS="1",
        POLARS_ASYNC_THREAD_COUNT="1",
        POLARS_MAX_BLOCKING_THREAD_COUNT="1",
    )


@needs_plugin
def test_rest_token_and_messages(
    server: RestServer,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    server.create(["ns", "t"], kv([1]))
    tokens = iter(f"token{i}" for i in range(100))
    use_rest(server, token=lambda: next(tokens))
    lf = pl.scan_iceberg("ns.t", catalog="sales")
    assert lf.collect().rows() == [(1,)]
    assert server.logins == ["Bearer token0", "Bearer token1"]
    # Loaded here, and still only a name elsewhere.
    data = lf.serialize()
    assert b"token" not in data
    assert server.origin.encode() not in data

    def refuse(uri: str) -> tuple[int, dict[str, str], str] | None:
        if not uri.endswith(T):
            return None
        message = f"ask {server.logins[-1]} at {server.uri} or https://h/x?sig={SECRET}"
        body = f'{{"error": {{"message": "{message}", "type": "Forbidden"}}}}'
        return status, {}, body

    status = 403
    server.on_request = refuse
    plmonkeypatch.setenv("POLARS_VERBOSE_SENSITIVE", "1")
    for show_messages in (False, True):
        status = 403
        use_rest(server, token=lambda: next(tokens), show_messages=show_messages)
        lf = pl.scan_iceberg("ns.t", catalog="sales")
        with pytest.raises(ComputeError, match="denies access to this table") as e:
            lf.collect()
        msg = str(e.value)
        assert "table 'ns.t' of catalog 'sales'" in msg
        assert (f"ask Bearer <token> at {server.origin} or https://h/x" in msg) == (
            show_messages
        )
        assert SECRET not in msg
        assert "/catalog" not in msg
        assert "ATTACH" not in msg
        assert "https://h/x" not in capfd.readouterr().err

        # Not in the error, and only logged if the service allows it.
        status = 501
        with pytest.raises(ComputeError, match="cannot answer") as e:
            pl.scan_iceberg("ns.t", catalog="sales").collect()
        assert "https://h/x" not in str(e.value)
        assert ("https://h/x" in capfd.readouterr().err) == show_messages

    def fail(*_: str) -> str:
        msg = "log in again"
        raise NotImplementedError(msg)

    # An error of a function is not a reason to use PyIceberg.
    use_rest(server, token=fail)
    set_iceberg_catalog_resolver(failing_catalog_resolver)
    failed = "of catalog 'sales' failed: NotImplementedError: log in again"
    with pytest.raises(ComputeError, match=failed):
        pl.scan_iceberg("ns.t", catalog="sales").collect()
    # The token would go to another machine in plain text.
    set_iceberg_rest_resolver(lambda _: IcebergRestAddress("http://h/private", fail))
    with pytest.raises(ComputeError, match="plain http to http://h,") as error:
        pl.scan_iceberg("ns.t", catalog="sales").collect()
    assert "catalogs.toml" not in str(error.value)


@needs_plugin
def test_rest_falls_back(
    server: RestServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tbl = server.create(["ns", "t"], kv([1]))
    use_rest(server)

    def scan() -> pl.LazyFrame:
        return pl.scan_iceberg("ns.t", catalog="sales")

    # Refused by the client.
    server.table = {"config": {"s3.remote-signing-enabled": "true"}}
    assert scan().collect().rows() == [(1,)]
    monkeypatch.setenv("POLARS_ICEBERG_PLANNER", "plugin")
    with pytest.raises(NotImplementedError, match="remote signing"):
        scan().collect()
    monkeypatch.delenv("POLARS_ICEBERG_PLANNER")
    # A name made up for a table without a metadata location is not opened.
    other = server.create(["ns", "other"], kv([9]))
    metadata = other.io.new_input(other.metadata_location).open().read()
    (tmp_path / "ns.t.metadata.json").write_bytes(metadata)
    monkeypatch.chdir(tmp_path)
    server.table["metadata-location"] = None
    assert scan().collect().rows() == [(1,)]
    server.table = {"config": {"py-io-impl": "module.FileIO"}}
    monkeypatch.setenv("POLARS_ICEBERG_PLANNER", "plugin")
    with pytest.raises(NotImplementedError, match="custom PyIceberg FileIO"):
        scan().collect()
    monkeypatch.delenv("POLARS_ICEBERG_PLANNER")
    # PyIceberg would ignore these.
    server.table = {"read-restrictions": {"required-column-projections": [1]}}
    with pytest.raises(ComputeError, match="restricts what may be read"):
        scan().collect()
    server.table = {}
    assert_frame_equal(
        pl.scan_iceberg("ns.t", catalog="sales", storage_options={"x": "y"}).collect(),
        pl.DataFrame({"k": [1]}),
    )

    def append(_: str) -> Catalog:
        server.catalog.load_table("ns.t").append(kv([3]))
        return server.catalog

    def replace(_: str) -> Catalog:
        server.catalog.drop_table("ns.t")
        server.create(["ns", "t"], kv([4]))
        return server.catalog

    # Refused by the client, or by the plugin for a codec that it cannot read. The table
    # changes before PyIceberg loads it.
    for config in ({"s3.remote-signing-enabled": "true"}, {}):
        with tbl.transaction() as tx:
            tx.set_properties({"write.avro.compression-codec": "bzip2"})
        tbl.append(kv([2]))
        server.table = {"config": config}

        set_iceberg_catalog_resolver(append)
        server.take_log()
        # The state that was loaded first is read.
        assert sorted(scan().collect()["k"]) == [1, 2]
        assert server.take_log() == ["config", T]

        set_iceberg_catalog_resolver(replace)
        with pytest.raises(ComputeError, match="the table changed while"):
            scan().collect()
        server.catalog.drop_table("ns.t")
        tbl = server.create(["ns", "t"], kv([1]))


@needs_plugin
def test_rest_read_during_a_merge(server: RestServer) -> None:
    tbl = server.create(["ns", "t"], kv([1]))
    use_rest(server)
    set_iceberg_catalog_resolver(failing_catalog_resolver)
    with table_reads() as reads:
        assert pl.scan_iceberg("ns.t", catalog="sales").collect().rows() == [(1,)]
    assert reads == {tbl.metadata.table_uuid}


@needs_plugin
def test_rest_server_plans_the_first_state(server: RestServer) -> None:
    first = server.create(["ns", "t"], kv([1])).current_snapshot().snapshot_id
    server.catalog.create_table("ns.empty", kv([]).schema)
    server.config = {
        "defaults": {},
        "overrides": {"scan-planning-mode": "server"},
        "endpoints": [
            "GET /v1/{prefix}/namespaces/{namespace}/tables/{table}",
            "POST /v1/{prefix}/namespaces/{namespace}/tables/{table}/plan",
        ],
    }
    # Without it, the plugin does not plan the table of PyIceberg.
    server.table = {"metadata-location": None}
    use_rest(server)

    for name, rows, plans in (("ns.t", [(1,)], [first]), ("ns.empty", [], [])):

        def append(_: str, name: str = name) -> Catalog:
            server.catalog.load_table(name).append(kv([2]))
            return RestCatalog("sales", uri=server.uri)

        set_iceberg_catalog_resolver(append)
        server.plans.clear()
        lf = pl.scan_iceberg(name, catalog="sales")
        assert lf.collect().rows() == rows
        assert [plan["snapshot-id"] for plan in server.plans] == plans

    # The error of PyIceberg quotes the metadata.
    def broken(uri: str) -> tuple[int, dict[str, str], str]:
        metadata = {"location": server.warehouse, "properties": {"a": SECRET}}
        answer = server.config if "config" in uri else {"metadata": metadata}
        return 200, {}, json.dumps(answer)

    def load(_: str) -> Catalog:
        server.on_request = None
        return RestCatalog("sales", uri=server.uri)

    server.on_request = broken
    set_iceberg_catalog_resolver(load)
    with pytest.raises(ComputeError, match="cannot read the metadata") as e:
        pl.scan_iceberg("ns.t", catalog="sales").collect()
    assert SECRET not in "".join(traceback.format_exception(e.value))
    assert e.value.__context__ is None


@needs_plugin
def test_rest_after_a_client_with_pyiceberg(server: RestServer) -> None:
    server.create(
        ["ns", "t"], pa.table({"k": [1], "d": pa.array([None], pa.decimal128(9, 2))})
    )
    set_iceberg_catalog_resolver(lambda _: server.catalog)
    lf = pl.scan_iceberg("ns.t", catalog="sales")
    lf.collect_schema()
    data = lf.serialize()
    assert b"pyiceberg.schema" not in data

    use_rest(server)
    set_iceberg_catalog_resolver(failing_catalog_resolver)
    assert pl.LazyFrame.deserialize(io.BytesIO(data)).collect().rows() == [(1, None)]

    with server.catalog.load_table("ns.t").update_schema() as update:
        update.rename_column("k", "l")
    with pytest.raises(ComputeError, match="the table schema changed"):
        pl.LazyFrame.deserialize(io.BytesIO(data)).collect()

    # Two names that differ in a space.
    server.create(["ns", "swap"], pa.table({"a b": [1], "ab": [2]}))
    set_iceberg_catalog_resolver(lambda _: server.catalog)
    lf = pl.scan_iceberg("ns.swap", catalog="sales")
    lf.collect_schema()
    data = lf.serialize()
    for old, new in (("a b", "x"), ("ab", "a b"), ("x", "ab")):
        with server.catalog.load_table("ns.swap").update_schema() as update:
            update.rename_column(old, new)
    with pytest.raises(ComputeError, match="the table schema changed"):
        pl.LazyFrame.deserialize(io.BytesIO(data)).collect()


def test_rest_resolver_is_for_reads(server: RestServer) -> None:
    server.create(["ns", "t"], kv([1]))
    use_rest(server)
    kv_frame = pl.LazyFrame({"k": [2]})
    kv_frame.sink_iceberg("ns.t", catalog="sales", mode="append")
    assert server.log == []
    assert server.catalog.load_table("ns.t").scan().to_arrow().num_rows == 2


def test_rest_resolver_without_catalog_resolver(
    server: RestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.create(["ns", "t"], kv([1]))
    # The config of PyIceberg has another catalog with the same name.
    other = new_catalog(tmp_path, "sales", pl.DataFrame({"k": [10, 20]}))
    monkeypatch.setattr(pyiceberg.catalog, "load_catalog", lambda _: other)
    set_iceberg_rest_resolver(lambda _: IcebergRestAddress(server.uri))

    def scan() -> pl.LazyFrame:
        return pl.scan_iceberg("ns.t", catalog="sales")

    def append() -> None:
        pl.LazyFrame({"k": [2]}).sink_iceberg("ns.t", catalog="sales", mode="append")

    if why_pyiceberg_loads() is None:
        assert scan().collect().rows() == [(1,)]
    # Only PyIceberg can read it.
    server.table = {"config": {"s3.remote-signing-enabled": "true"}}
    for query in (lambda: scan().collect(), append):
        with pytest.raises(ComputeError, match="but no PyIceberg catalog"):
            query()
    for catalog, rows in ((server.catalog, 1), (other, 2)):
        assert catalog.load_table("ns.t").scan().to_arrow().num_rows == rows

    set_iceberg_catalog_resolver(pyiceberg.catalog.load_catalog)
    append()
    assert other.load_table("ns.t").scan().to_arrow().num_rows == 3
