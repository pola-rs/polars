"""Iceberg REST catalogs attached with `ATTACH`, next to `register_catalog`."""

from __future__ import annotations

import json
import os
import pickle
import re
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

import polars as pl
from polars.exceptions import (
    ComputeError,
    InvalidOperationError,
    PolarsError,
    SQLInterfaceError,
)
from polars.testing import assert_frame_equal

pytest.importorskip("polars_iceberg")
pytest.importorskip("pyiceberg.catalog.sql")

import pyarrow as pa
from pyiceberg.types import StringType

from tests.unit.io.cloud.conftest import s3  # noqa: F401
from tests.unit.io.iceberg_rest import (
    SECRET,
    attach_sql,
    error,
    rest_server,
)
from tests.unit.io.test_iceberg import (
    run_without_pyiceberg,
    sqlcatalog_uses_null_pool_connections,  # noqa: F401
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from tests.unit.io.cloud.conftest import CountingS3
    from tests.unit.io.iceberg_rest import RestServer

pytestmark = [
    pytest.mark.skipif(
        "polars.io_plugin.iceberg.v2"
        not in pytest.importorskip("polars_iceberg")._polars_io_plugin_ids,
        reason="polars_iceberg without iceberg.v2",
    ),
    pytest.mark.write_disk,
    pytest.mark.usefixtures("sqlcatalog_uses_null_pool_connections"),
]

CONFIG = "config?warehouse=w"
ATTACH_OAUTH2 = (
    "'w' AS c (TYPE iceberg, CATALOG 'default', AUTHORIZATION_TYPE 'oauth2')"
)
T = "namespaces/ns/tables/t"


def kv(keys: list[int]) -> pa.Table:
    return pa.table({"k": pa.array(keys, pa.int64())})


def keys(ctx: pl.SQLContext[pl.LazyFrame], sql: str) -> list[int]:
    return sorted(ctx.execute(sql, eager=True)["k"].to_list())


def storage_credential(config: dict[str, str]) -> dict[str, Any]:
    return {"storage-credentials": [{"prefix": "s3://b", "config": config}]}


def attached(server: RestServer) -> pl.SQLContext[pl.LazyFrame]:
    ctx = pl.SQLContext()
    ctx.execute(attach_sql(server.uri))
    return ctx


@pytest.fixture
def server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[RestServer]:
    # No S3 endpoint from this machine.
    for name in [
        "AWS_ENDPOINT_URL",
        "AWS_ENDPOINT_URL_S3",
        "AWS_ENDPOINT",
        "POLARS_ICEBERG_REST_URI",
        "POLARS_ICEBERG_REST_TOKEN",
        "POLARS_ICEBERG_REST_WAREHOUSE",
        "POLARS_ICEBERG_REST_ALLOW_HTTP",
        "POLARS_ICEBERG_REST_AUTHORIZATION_TYPE",
        "POLARS_ICEBERG_REST_SIGV4_SERVICE",
        "POLARS_ICEBERG_REST_SIGV4_REGION",
        "POLARS_ICEBERG_REST_ACCESS_DELEGATION_MODE",
        "POLARS_ICEBERG_REST_CLIENT_ID",
        "POLARS_ICEBERG_REST_CLIENT_SECRET",
        "POLARS_ICEBERG_REST_OAUTH2_SERVER_URI",
        "POLARS_ICEBERG_REST_OAUTH2_SCOPE",
        "AWS_PROFILE",
        "AWS_DEFAULT_PROFILE",
        "AWS_ROLE_ARN",
        "AWS_WEB_IDENTITY_TOKEN_FILE",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AWS_SKIP_SIGNATURE",
        "AWS_ENDPOINT_URL_STS",
        "AWS_METADATA_ENDPOINT",
        "AWS_EC2_METADATA_SERVICE_ENDPOINT",
    ]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no_config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no_credentials"))
    with rest_server(tmp_path / "rest") as server:
        yield server


@pytest.fixture(autouse=True)
def catalogs_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # Not the file of this user.
    path = tmp_path / "catalogs.toml"
    monkeypatch.setenv("POLARS_CATALOGS_FILE", str(path))
    return path


def test_names(server: RestServer) -> None:
    server.create(["ns", "t"], kv([1]))
    server.create(["ns", "sub", "t"], kv([2]))
    server.create(["n s", "x/%é"], kv([3]))
    server.create(["ns", "a$b"], kv([4]))
    ctx = attached(server)
    assert keys(ctx, "SELECT k FROM c.ns.t") == [1]
    assert keys(ctx, "SELECT k FROM c.ns.sub.t") == [2]
    assert keys(ctx, 'SELECT k FROM c."n s"."x/%é"') == [3]
    assert keys(ctx, 'SELECT k FROM c.ns."a$b"') == [4]
    assert server.take_log() == [
        CONFIG,
        T,
        "namespaces/ns%1Fsub/tables/t",
        "namespaces/n%20s/tables/x%2F%25%C3%A9",
        "namespaces/ns/tables/a%24b",
    ]
    ctx.execute("USE c.ns")
    assert keys(ctx, "SELECT k FROM t") == [1]
    # A registered table and a CTE come first.
    assert keys(ctx, "WITH t AS (SELECT 9 AS k) SELECT k FROM t") == [9]
    ctx.register("c.ns.sub.t", pl.LazyFrame({"k": [7]}))
    assert keys(ctx, "SELECT k FROM c.ns.sub.t") == [7]
    # Two tables of one dotted name.
    with pytest.raises(SQLInterfaceError, match="the same dotted name"):
        ctx.execute('SELECT * FROM c.a.b.t, c."a.b".t')
    ctx.execute("USE c")
    # Also if the second is no table of the catalog.
    for sql in ['SELECT * FROM c."ns.t"', 'TABLE c."ns.t"']:
        with pytest.raises(SQLInterfaceError, match="the same dotted name"):
            ctx.execute(f"SELECT * FROM c.ns.t UNION ALL {sql}")
    with pytest.raises(SQLInterfaceError, match="relation 't' was not found"):
        ctx.execute("SELECT * FROM t", eager=True)
    with pytest.raises(ComputeError, match="cannot be part of the name of a schema"):
        ctx.execute('SELECT * FROM c."..".t', eager=True)


def test_without_pyiceberg(server: RestServer) -> None:
    server.create(["ns", "t"], kv([1, 2]))
    code = f"""
ctx = pl.SQLContext()
ctx.execute({attach_sql(server.uri)!r})
out = ctx.execute("SELECT k FROM c.ns.t WHERE k > 1", eager=True)
assert out.rows() == [(2,)]
"""
    run_without_pyiceberg(code)


def test_local_names_after_use(
    server: RestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.create(["ns", "t"], kv([1]))
    server.create(["ns", "t.csv"], kv([2]))
    monkeypatch.chdir(tmp_path)
    pl.DataFrame({"k": [3]}).write_csv("t.csv")
    ctx = attached(server)
    ctx.execute("USE c.ns")
    assert keys(ctx, "SELECT k FROM 't.csv'") == [3]
    # The catalog gets no address, which can hold a signature.
    for sql, message in [
        ("SELECT * FROM", "was not found"),
        ("DROP TABLE", "in single quotes is a file"),
    ]:
        with pytest.raises(SQLInterfaceError, match=message):
            ctx.execute(f"{sql} 'https://h/t.parquet?sig={SECRET}'", eager=True)
    ctx.register("l", pl.LazyFrame({"k": [4]}))
    sql = "SELECT table_name FROM information_schema.columns"
    assert ctx.execute(sql, eager=True).rows() == [("l",)]
    assert server.log == []
    assert keys(ctx, 'SELECT k FROM "t.csv"') == [2]
    # The path is also the full name of the table.
    pl.DataFrame({"k": [5]}).write_csv("c.ns.t.csv")
    sql = "SELECT k FROM 'c.ns.t.csv' UNION ALL SELECT k FROM c.ns.\"t.csv\""
    assert keys(ctx, sql) == [2, 5]
    # Names in single quotes have no position in the parser.
    pl.DataFrame({"k": [6], "t": [{"k": 7}]}).write_parquet("t.parquet")
    sql = "SELECT k FROM 't' UNION ALL SELECT t.k FROM 't.parquet'"
    assert keys(ctx, sql) == [1, 7]


def test_one_lookup_per_statement(server: RestServer) -> None:
    tbl = server.create(["ns", "t"], kv([1, 2]))
    old = tbl.current_snapshot().snapshot_id
    with tbl.update_schema() as update:
        update.add_column("v", StringType())
    tbl.append(pa.table({"k": pa.array([3], pa.int64()), "v": ["x"]}))
    ctx = attached(server)
    # The same catalog: one client, and one lookup in a statement.
    ctx.execute(attach_sql(f"{server.uri}/", "d"))
    lf = ctx.execute(
        f"""
        SELECT
          (SELECT count(*) FROM c.ns.t AS a JOIN d.ns.t AS b USING (k)) AS now,
          (SELECT count(*) FROM c.ns.t FOR VERSION AS OF {old}) AS old
        """
    )
    # Nothing is sent before the query runs.
    assert server.log == []
    assert lf.collect().row(0) == (3, 2)
    assert server.take_log() == [CONFIG, T]
    # The old snapshot has its own schema.
    sql = f"SELECT * FROM d.ns.t AT (VERSION => {old})"
    assert ctx.execute(sql, eager=True).columns == ["k"]
    assert server.take_log() == [T]
    # A query with parameters is planned by `execute`.
    ctx.execute("SELECT k FROM c.ns.t WHERE k > ?", params=[1])
    assert server.take_log() == [T]
    # An error names the table as the read does.
    with pytest.raises(
        ComputeError, match=r"'d\.ns\.gone': not found, or it is a view"
    ):
        ctx.execute("SELECT * FROM d.ns.gone", eager=True)
    with pytest.raises(ComputeError, match="`<table> FOR VERSION AS OF 'audit'`"):
        ctx.execute("SELECT * FROM c.ns.t.branch_audit", eager=True)


def test_states(server: RestServer) -> None:
    tbl = server.create(["ns", "t"], kv([1]))
    ctx = attached(server)
    old = ctx.execute("SELECT k FROM c.ns.t")
    assert old.collect()["k"].to_list() == [1]
    tbl.append(kv([2]))
    # A plan keeps the state it read. A new statement reads the new one.
    assert old.collect()["k"].to_list() == [1]
    assert keys(ctx, "SELECT k FROM c.ns.t") == [1, 2]
    # An answer without a metadata location.
    server.table = {"metadata-location": None}
    assert keys(ctx, "SELECT k FROM c.ns.t") == [1, 2]


def test_with_registered_catalog(server: RestServer, tmp_path: Path) -> None:
    server.create(["ns", "t"], kv([1, 2, 3]))
    with rest_server(tmp_path / "lake") as lake:
        lake.create(["ns", "t"], kv([1, 2]))
        ctx = attached(server)
        ctx.register_catalog("lake", lake.catalog)
        assert keys(ctx, "SELECT k FROM lake.ns.t JOIN c.ns.t USING (k)") == [1, 2]
        assert server.take_log() == [CONFIG, T]
        ctx.execute("INSERT INTO lake.ns.t SELECT k FROM c.ns.t WHERE k = 3")
        assert server.take_log() == [T]
        assert keys(ctx, "SELECT k FROM lake.ns.t") == [1, 2, 3]
        ctx.execute(
            "MERGE INTO lake.ns.t USING c.ns.t AS s ON t.k = s.k"
            " WHEN MATCHED AND s.k > 1 THEN DELETE"
        )
        assert server.take_log() == [T]
        assert keys(ctx, "SELECT k FROM lake.ns.t") == [1]


def test_config(server: RestServer) -> None:
    server.create(["a", "b", "t"], kv([1]))
    server.config = {
        "defaults": {"prefix": "unused", "namespace-separator": "%2E"},
        "overrides": {"prefix": "ws/x%20y", "uri": f"{server.origin}/catalog/"},
    }
    ctx = attached(server)
    assert keys(ctx, "SELECT k FROM c.a.b.t") == [1]
    assert server.take_log() == [CONFIG, "ws/x%20y/namespaces/a%2Eb/tables/t"]
    with pytest.raises(ComputeError, match=r"namespace 'a\.b' cannot be named"):
        ctx.execute('SELECT * FROM c."a.b".t', eager=True)

    # The next read repeats a failed config call. `OR REPLACE` renews the client.
    ctx.execute(attach_sql(server.uri, "d"))
    ctx.execute(attach_sql(server.uri, "d", how="OR REPLACE"))
    for prefix in ["a/%2e%2e/b", "a?b", "a//b"]:
        server.config = {"overrides": {"prefix": prefix}}
        with pytest.raises(ComputeError, match="prefix that is not valid"):
            ctx.execute("SELECT * FROM c.a.b.t", eager=True)
    for separator in ["%2F", ""]:
        server.config = {
            "defaults": {"namespace-separator": "%1F"},
            "overrides": {"namespace-separator": separator},
        }
        with pytest.raises(ComputeError, match="separator that is not valid"):
            ctx.execute("SELECT * FROM c.a.b.t", eager=True)
    # An empty override wins: no prefix. A default address does not replace ours.
    defaults = {"prefix": "unused", "uri": "https://unused.test"}
    server.config = {"defaults": defaults, "overrides": {"prefix": ""}}
    server.take_log()
    assert keys(ctx, "SELECT k FROM c.a.b.t") == [1]
    assert keys(ctx, "SELECT k FROM d.a.b.t") == [1]
    t = "namespaces/a%1Fb/tables/t"
    assert server.take_log() == [CONFIG, t, t]


def test_redirects(server: RestServer, tmp_path: Path) -> None:
    server.create(["ns", "t"], kv([1]))
    target = f"/catalog/v1/{T}"

    with rest_server(tmp_path / "other") as other:
        ctx = attached(server)
        server.config = {"overrides": {"uri": other.uri}}
        match = f"refers to another address, {other.origin}. Attach that address"
        with pytest.raises(ComputeError, match=match):
            ctx.execute("SELECT * FROM c.ns.t", eager=True)
        server.config = {}
        server.on_request = lambda uri: (
            (307, {"Location": f"{other.uri}?sig={SECRET}"}, "")
            if "/tables/" in uri
            else None
        )
        with pytest.raises(ComputeError, match=match) as info:
            ctx.execute("SELECT * FROM c.ns.t", eager=True)
        assert SECRET not in str(info.value)
        assert other.log == []
    # Within the server.
    server.on_request = lambda uri: (
        (307, {"Location": target}, "") if "/moved/" in uri else None
    )
    server.config = {"overrides": {"prefix": "moved"}}
    ctx = attached(server)
    assert keys(ctx, "SELECT k FROM c.ns.t") == [1]


@pytest.mark.parametrize(
    ("config", "table", "message"),
    [
        ({}, {"config": {"scan-planning-mode": "server"}}, "plans the scans"),
        ({"scan-planning-mode": "new"}, {}, "plans the scans"),
        ({}, {"read-restrictions": {"required-filter": {}}}, "restricts what may be"),
        ({}, {"config": {"s3.remote-signing-enabled": "true"}}, "remote signing"),
        ({"s3.remote-signing-enabled": "1"}, {}, "remote signing"),
        (
            {},
            storage_credential({"s3.remote-signing-enabled": "true"}),
            "remote signing",
        ),
        ({}, {"config": {"s3.endpoint": "http://h:9100/?x"}}, "at http://h:9100. Set"),
        ({"s3.endpoint": "http://h:9100"}, {}, "AWS_ENDPOINT_URL"),
        (
            {},
            storage_credential({"s3.endpoint": "http://h:9100"}),
            "at http://h:9100. Set",
        ),
    ],
)
def test_refused_tables(
    server: RestServer, config: Any, table: Any, message: str
) -> None:
    server.create(["ns", "t"], kv([1]))
    server.config = {"defaults": config, "overrides": {}}
    server.table = table
    ctx = attached(server)
    with pytest.raises(ComputeError, match=message):
        ctx.execute("SELECT * FROM c.ns.t", eager=True)


@pytest.mark.parametrize(
    ("key", "good", "bad", "order"),
    [
        (
            "s3.endpoint",
            "https://s3.eu-west-1.amazonaws.com",
            "http://h:9100",
            ["defaults", "table", "overrides"],
        ),
        (
            "s3.remote-signing-enabled",
            "false",
            "true",
            ["defaults", "table", "overrides"],
        ),
        (
            "scan-planning-mode",
            "client",
            "server",
            ["defaults", "overrides", "table"],
        ),
    ],
)
def test_precedence_of_settings(
    server: RestServer, key: str, good: str, bad: str, order: list[str]
) -> None:
    server.create(["ns", "t"], kv([1]))
    # The last one that is given wins over the opposite in the ones before it.
    for n in [2, 3]:
        for winner, loser in [(good, bad), (bad, good)]:
            values: dict[str, Any] = {where: {} for where in order}
            for where in order[:n]:
                values[where] = {key: loser}
            values[order[n - 1]] = {key: winner}
            server.table = {"config": values.pop("table")}
            server.config = values
            ctx = attached(server)
            if winner == good:
                assert keys(ctx, "SELECT k FROM c.ns.t") == [1]
            else:
                with pytest.raises(ComputeError, match="the catalog"):
                    ctx.execute("SELECT * FROM c.ns.t", eager=True)


def test_endpoint_of_the_environment(
    server: RestServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.create(["ns", "t"], kv([1]))
    server.table = {"config": {"s3.endpoint": "http://minio:9000"}}
    ctx = attached(server)
    monkeypatch.setenv("AWS_ENDPOINT_URL", "http://localhost:9000")
    assert keys(ctx, "SELECT k FROM c.ns.t") == [1]


def test_offered_credentials(server: RestServer) -> None:
    server.create(["ns", "t"], kv([1]))
    server.table = {
        "config": {"s3.access-key-id": SECRET, "s3.secret-access-key": SECRET},
        "storage-credentials": [{"prefix": "s3://", "config": {"x": SECRET}}],
    }
    ctx = pl.SQLContext()
    ctx.execute(
        f"ATTACH 'w' AS c (TYPE iceberg, URI '{server.uri}', "
        "ACCESS_DELEGATION_MODE 'none')"
    )
    lf = ctx.execute("SELECT k FROM c.ns.t")
    assert lf.collect().item() == 1
    assert "x-iceberg-access-delegation" not in server.headers[-1]
    assert "c.ns.t" in lf.explain(optimized=False)
    assert SECRET not in lf.explain() + lf.explain(optimized=False) + repr(lf)
    with pytest.raises(ComputeError, match=r"'c\.ns\.t' cannot be serialized"):
        pickle.dumps(lf)
    gone = server.create(["ns", "gone"], kv([1]))
    location = gone.location().removeprefix("file://")
    for path in Path(location, "metadata").glob("*.avro"):
        path.unlink()
    with pytest.raises(OSError, match="came from the environment") as info:
        ctx.execute("SELECT k FROM c.ns.gone", eager=True)
    assert SECRET not in str(info.value)


def on_s3(server: RestServer, storage: CountingS3) -> list[str]:
    """Keep new tables on `storage`. Returns the access keys of Polars, as they come."""
    server.warehouse = f"s3://{uuid.uuid4().hex}"
    storage.client.create_bucket(Bucket=server.warehouse.removeprefix("s3://"))
    server.catalog.properties.update(
        {
            "s3.endpoint": storage.endpoint,
            "s3.region": "us-east-1",
            "s3.access-key-id": "writer",
            "s3.secret-access-key": "x",
            # The test server cannot read the uploads of PyArrow.
            "py-io-impl": "pyiceberg.io.fsspec.FsspecFileIO",
        }
    )
    used: list[str] = []

    def on_request(environ: dict[str, Any]) -> Any:
        key = environ["HTTP_AUTHORIZATION"].split("=")[1].split("/")[0]
        if key != "writer":
            used.append(key)
        is_refused = key == "refused" and environ["PATH_INFO"].endswith(".parquet")
        return f"<Token>{SECRET * 2}</Token>".encode() if is_refused else None

    storage.on_request = on_request
    return used


def vended(key: str, prefix: str, expiry: str = "") -> dict[str, Any]:
    config = {
        "s3.access-key-id": key,
        "s3.secret-access-key": SECRET,
        "s3.session-token": SECRET * 2,
        "s3.session-token-expires-at-ms": expiry,
    }
    return {"prefix": prefix, "config": config}


FAR = "99999999999999"


def test_vended_credentials(
    server: RestServer,
    s3: CountingS3,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    used = on_s3(server, s3)
    for name in ["t", "u"]:
        server.create(["ns", name], kv([1]))
    # Nothing comes from the environment.
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "env")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "env")
    monkeypatch.setenv("AWS_ENDPOINT_URL_S3", "http://127.0.0.1:1")
    monkeypatch.setenv("AWS_SKIP_SIGNATURE", "true")
    server.config["overrides"] = {
        "s3.endpoint": s3.endpoint,
        "s3.access-key-id": "all",
        "s3.secret-access-key": "x",
    }
    bucket = server.warehouse
    server.table = {
        "config": {"s3.access-key-id": "table", "s3.secret-access-key": "x"},
        "storage-credentials": [
            vended("bucket", bucket),
            vended("t", f"{bucket}/t1", FAR),
            vended("other", "s3://other"),
        ],
    }
    ctx = attached(server)
    used.clear()
    sql = "SELECT k FROM c.ns.t"
    lf = ctx.execute(sql)
    assert lf.collect().item() == 1
    assert set(used) == {"t"}
    assert SECRET not in lf.explain() + lf.explain(optimized=False) + repr(lf)
    delegation = [h.get("x-iceberg-access-delegation") for h in server.headers]
    assert delegation == [None, "vended-credentials"]
    used.clear()
    assert keys(ctx, "SELECT k FROM c.ns.u") == [1]
    assert set(used) == {"bucket"}

    # The next statement has new keys, after some that the storage refuses.
    server.table["storage-credentials"] = [vended("refused", bucket)]
    with pytest.raises(OSError, match="ACCESS_DELEGATION_MODE 'none'") as e:
        ctx.execute(sql, eager=True)
    assert SECRET not in str(e.value)
    server.table["storage-credentials"] = []
    used.clear()
    assert keys(ctx, sql) == [1]
    assert set(used) == {"table"}

    server.config["overrides"] = {"s3.endpoint": s3.endpoint}
    ctx = attached(server)
    metadata = server.catalog.load_table(("ns", "t")).metadata.model_dump(mode="json")
    server.table = {
        "metadata": {**metadata, "location": f"s3://u:{SECRET}@b/t#{SECRET}"},
        "storage-credentials": [vended("other", "s3://other")],
    }
    with pytest.raises(
        ComputeError, match=r"no storage credentials that Polars can use.* s3://b/t\."
    ) as info:
        ctx.execute(sql, eager=True)
    assert SECRET not in str(info.value)


def test_vended_credentials_are_renewed(
    server: RestServer,
    s3: CountingS3,  # noqa: F811
) -> None:
    used = on_s3(server, s3)
    server.create(["ns", "t"], kv([1]))
    server.config["overrides"] = {"s3.endpoint": s3.endpoint}

    loads: list[str] = []

    def on_second_load(action: Callable[[], Any]) -> None:
        """The first load gives keys that are no longer valid."""
        server.table = {
            "storage-credentials": [vended("expired", server.warehouse, "1000")]
        }
        loads.clear()

        def on_request(uri: str) -> None:
            if uri.endswith(T):
                loads.append(uri)
                if len(loads) == 2:
                    action()

        server.on_request = on_request

    new = {"storage-credentials": [vended("new", server.warehouse, FAR)]}
    on_second_load(lambda: setattr(server, "table", new))
    ctx = attached(server)
    used.clear()
    lf = ctx.execute("SELECT k FROM c.ns.t")
    lf.collect_schema()
    ctx.execute("DETACH c")
    assert lf.collect().item() == 1
    assert set(used) == {"new"}
    assert len(loads) == 2

    # Not with the keys of another table that has the name.
    def replace_table() -> None:
        server.catalog.drop_table(("ns", "t"))
        server.create(["ns", "t"], kv([2]))

    on_second_load(replace_table)
    ctx = attached(server)
    with pytest.raises(OSError, match="no more storage credentials"):
        ctx.execute("SELECT k FROM c.ns.t", eager=True)


def test_vended_credentials_are_for_one_location(
    server: RestServer,
    s3: CountingS3,  # noqa: F811
) -> None:
    on_s3(server, s3)
    server.create(["ns", "t"], kv([1]))
    server.config["overrides"] = {"s3.endpoint": s3.endpoint}
    # A prefix that has the metadata of the table and not its data.
    prefix = f"{server.warehouse}/t1/metadata"
    metadata = server.catalog.load_table(("ns", "t")).metadata.model_dump(mode="json")
    server.table = {
        "metadata": {**metadata, "location": prefix},
        "storage-credentials": [vended("x", prefix)],
    }
    with pytest.raises(ComputeError, match=r"outside the storage(?s:.*)MODE 'none'"):
        attached(server).execute("SELECT k FROM c.ns.t", eager=True)
    # Other files of the table are in another store.
    data = vended("y", f"{server.warehouse}/archive")
    data["config"]["s3.endpoint"] = "http://127.0.0.1:1"
    server.table = {"storage-credentials": [vended("x", server.warehouse), data]}
    with pytest.raises(ComputeError, match="in several stores"):
        attached(server).execute("SELECT k FROM c.ns.t", eager=True)
    data["config"]["s3.endpoint"] = f"{s3.endpoint}/"
    assert keys(attached(server), "SELECT k FROM c.ns.t") == [1]
    # A region that cannot be part of the address of S3.
    server.config["overrides"] = {"s3.region": "xn--"}
    server.table = {"storage-credentials": [vended("x", server.warehouse)]}
    with pytest.raises(ComputeError, match="region 'xn--' is not valid"):
        attached(server).execute("SELECT k FROM c.ns.t", eager=True)
    server.config["overrides"] = {"s3.endpoint": s3.endpoint}
    # No keys at all: those of the environment.
    config = {"s3.region": "x", "s3.session-token-expires-at-ms": "1"}
    entry = {"prefix": server.warehouse, "config": config}
    server.table = {"storage-credentials": [entry]}
    with pytest.raises(ComputeError, match="Set AWS_ENDPOINT_URL"):
        attached(server).execute("SELECT k FROM c.ns.t", eager=True)


def test_signed_metadata_location(server: RestServer) -> None:
    tbl = server.create(["ns", "t"], kv([1]))
    server.table = {"metadata-location": f"s3://b/m.json?sig={SECRET}#{SECRET}"}
    ctx = attached(server)
    assert keys(ctx, "SELECT k FROM c.ns.t") == [1]
    server.table["metadata"] = {"format-version": 99}
    for address in ["s3://b", f"https://u:{SECRET}@b", f"s3://u:{SECRET}@b"]:
        server.table["metadata-location"] = f"{address}/m.json?sig={SECRET}#{SECRET}"
        with pytest.raises(PolarsError, match=r"://b/m\.json") as info:
            ctx.execute("SELECT * FROM c.ns.t", eager=True)
        assert SECRET not in str(info.value)
    tbl.append(kv([2]))
    metadata = json.loads(tbl.metadata.model_dump_json())
    url = "https://h/old.json"
    metadata["metadata-log"][-1]["metadata-file"] = f"{url}?sig={SECRET}"
    metadata["snapshots"][0]["manifest-list"] = f"https://h/m.avro?sig={SECRET}"
    server.table = {"metadata": metadata}
    out = ctx.execute('SELECT file FROM c.ns."t$metadata_log_entries"', eager=True)
    assert url in out["file"].to_list()
    out = ctx.execute('SELECT manifest_list FROM c.ns."t$snapshots"', eager=True)
    assert out["manifest_list"][0] == "https://h/m.avro"
    server.table["metadata-location"] = f"https://u:{SECRET}@h/m.json?sig={SECRET}"
    out = ctx.execute('SELECT file FROM c.ns."t$metadata_log_entries"', eager=True)
    assert out["file"][-1] == "https://h/m.json"
    # A value that is not valid.
    metadata["snapshots"][0]["schema-id"] = SECRET
    for table in ["t", "t$refs"]:
        with pytest.raises(PolarsError, match="expected i32") as info:
            ctx.execute(f'SELECT * FROM c.ns."{table}"', eager=True)
        assert SECRET not in str(info.value)


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (error(401, "NotAuthorizedException"), "requires a login"),
        # The body is cut off.
        ((401, {"Content-Length": "9"}, ""), "requires a login"),
        (
            error(403, "ForbiddenException"),
            r"denies access to this table(?s:.*)ACCESS_DELEGATION_MODE 'none'",
        ),
        (
            error(400, f"a/{SECRET}"),
            r"refuses the request \(status 400 of(?s:.*)POLARS_VERBOSE_SENSITIVE=1",
        ),
        ((200, {}, f"<html>{SECRET}"), "does not answer as an Iceberg REST catalog"),
    ],
)
def test_error_answers(server: RestServer, answer: Any, message: str) -> None:
    server.on_request = lambda uri: answer if "/tables/" in uri else None
    ctx = attached(server)
    with pytest.raises(ComputeError, match=message) as info:
        ctx.execute("SELECT * FROM c.ns.t", eager=True)
    assert SECRET not in str(info.value)


@pytest.mark.parametrize("status", [400, 404])
def test_config_error_names_the_warehouse(server: RestServer, status: int) -> None:
    server.on_request = lambda uri: error(status, "Refused")
    for warehouse, message in [("w x", "warehouse 'w x'"), ("", "no warehouse given")]:
        ctx = pl.SQLContext()
        ctx.execute(attach_sql(server.uri, warehouse=warehouse))
        with pytest.raises(ComputeError, match=message):
            ctx.execute("SELECT * FROM c.ns.t", eager=True)


def test_ownership(server: RestServer, tmp_path: Path) -> None:
    server.create(["ns", "t"], kv([1]))
    ctx = attached(server)
    with pytest.raises(SQLInterfaceError, match="attached already"):
        ctx.execute(attach_sql(server.uri))
    with pytest.raises(InvalidOperationError, match="use DETACH"):
        ctx.register_catalog("c", server.catalog)
    with pytest.raises(InvalidOperationError, match="use DETACH"):
        ctx.unregister_catalog("c")
    ctx.register_catalog("lake", server.catalog, default_namespace="ns", default=True)
    for sql in [attach_sql(server.uri, "lake", how="OR REPLACE"), "DETACH lake"]:
        with pytest.raises(SQLInterfaceError, match="use `unregister_catalog`"):
            ctx.execute(sql)
    ctx.execute(attach_sql(server.uri, "lake", how="IF NOT EXISTS"))
    with pytest.raises(SQLInterfaceError, match="cannot be combined"):
        ctx.execute(attach_sql(server.uri, how="OR REPLACE IF NOT EXISTS"))
    with pytest.raises(SQLInterfaceError, match="'x' is not attached"):
        ctx.execute("DETACH x")
    ctx.execute("DETACH IF EXISTS x")

    # Scope exit detaches `d`, and restores the default catalog and current namespace.
    with ctx:
        ctx.execute(attach_sql(server.uri, "d"))
        ctx.execute("USE d.other")
    assert [name for name, _ in ctx._ctxt.attached_catalogs()] == ["c"]
    assert ctx._ctxt.current_catalog() == ("lake", ["ns"])
    # They stay if the same catalog has the name again, and not if another one has.
    ctx.execute("USE c.ns")
    with ctx:
        ctx.execute("DETACH c")
        assert ctx._ctxt.current_catalog() is None
        ctx.execute(attach_sql(server.uri))
    assert ctx._ctxt.current_catalog() == ("c", ["ns"])
    with ctx:
        ctx.execute(attach_sql(server.uri, warehouse="w2", how="OR REPLACE"))
    assert ctx._ctxt.current_catalog() is None


LOGIN = "(TYPE iceberg, URI 'https://h', AUTHORIZATION_TYPE"


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ("", "needs a TYPE"),
        ("(TYPE iceberg)", "needs the address"),
        ("(TYPE delta, URI 'http://h')", "unsupported ATTACH TYPE"),
        ("(TYPE iceberg, TYPE iceberg)", "given twice"),
        ("(TYPE iceberg, URI x)", "string in single quotes"),
        ("(TYPE iceberg, URI 'https://s3cr3t@h')", "no user info"),
        ("(TYPE iceberg, ENDPOINT 'http://h')", "with URI"),
        ("(TYPE iceberg, CATALOG 's3cr3t')", "needs catalogs.toml, which is not at"),
        ("(TYPE iceberg, URI 'http://h', CATALOG 'default')", "cannot be combined"),
        ("(TYPE iceberg, CATALOG 'default', TOKEN 's3cr3t')", "cannot be combined"),
        ("(TYPE iceberg, TOKEN 's3cr3t')", "needs the address"),
        ("(TYPE iceberg, CATALOG_TYPE 'rest')", "is not needed"),
        ("(TYPE iceberg, URI 'https://h', TOKEN s3cr3t)", "in single quotes"),
        ("(TYPE iceberg, URI 'https://h', TOKEN 'Bearer s3cr3t')", "without `Bearer`"),
        ("(TYPE iceberg, URI 'http://h', TOKEN 's3cr3t')", "_ALLOW_HTTP=true"),
        ("(TYPE iceberg, PASSWORD 's3cr3t')", "not support PASSWORD"),
        (
            "(TYPE iceberg, CLIENT_SECRET 's3cr3t')",
            "'oauth2' reads from POLARS_ICEBERG_REST_CLIENT_SECRET",
        ),
        ("(TYPE iceberg, REGION 's3cr3t')", "unknown ATTACH option 'REGION'"),
        (f"{LOGIN} 's3cr3t')", "takes 'sigv4', 'oauth2' or 'none'"),
        (f"{LOGIN} 'oauth2')", "'oauth2' needs CATALOG 'default'"),
        (f"{LOGIN} 'sigv4')", "needs SIGV4_SERVICE, .*_REST_SIGV4_SERVICE"),
        (f"{LOGIN} 'sigv4', SIGV4_SERVICE 'glue')", "needs SIGV4_REGION"),
        (f"{LOGIN} 'sigv4', TOKEN 's3cr3t')", "combined with TOKEN"),
        ("(TYPE iceberg, URI 'h://h', ACCESS_DELEGATION_MODE 'x')", "must be a URL"),
        (
            "(TYPE iceberg, URI 'http://h', ACCESS_DELEGATION_MODE 's3cr3t')",
            "takes 'vended_credentials'",
        ),
        (f"{LOGIN} 'none', SIGV4_REGION 'x')", "need AUTHORIZATION_TYPE 'sigv4'"),
        (
            f"{LOGIN} 'sigv4', SIGV4_SERVICE 's3cr3t/', SIGV4_REGION 'x')",
            "are names such as",
        ),
        ("(TYPE iceberg, URI = 's3cr3t')", "invalid ATTACH statement"),
        ("(TYPE iceberg, 's3cr3t' TOKEN)", "invalid ATTACH statement"),
    ],
)
def test_refused_options(
    options: str, message: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("POLARS_ICEBERG_REST_ALLOW_HTTP", raising=False)
    with pytest.raises(PolarsError, match=message) as info:
        pl.SQLContext().execute(f"ATTACH 'w' AS c {options}")
    assert SECRET not in str(info.value)


@pytest.mark.parametrize(
    "sql",
    [
        "ATTACHX 'w' AS c (TYPE iceberg, TOKEN 's3cr3t')",
        "EXPLAIN ATTACH 'w' AS c (TYPE iceberg, TOKEN = 's3cr3t')",
        "ATTACH 'w' AS c (TYPE iceberg, TOKEN\n's3cr3t",
        "DESCRIBE x (\"token\" /* x */ E's3cr3t')",
    ],
)
def test_no_secrets_in_parser_errors(sql: str) -> None:
    with pytest.raises(SQLInterfaceError, match="cannot be parsed") as info:
        pl.SQLContext().execute(sql)
    assert SECRET not in str(info.value)


@pytest.mark.parametrize("how", ["EXPLAIN", "DESCRIBE"])
def test_no_secrets_in_refused_statements(how: str) -> None:
    with pytest.raises(SQLInterfaceError, match="queries only") as info:
        pl.SQLContext().execute(f"{how} ATTACH (TOKEN = 's3cr3t') AS c")
    assert SECRET not in str(info.value)


@pytest.mark.parametrize(
    "condition", ["token = 'a'", "kind = 'token'", "kind IN ('token', 'x')"]
)
def test_parser_errors_show_the_word_token(condition: str) -> None:
    with pytest.raises(SQLInterfaceError, match="ANDX"):
        pl.SQLContext().execute(f"SELECT * FROM t WHERE {condition} ANDX x")


def test_refused_statements(server: RestServer) -> None:
    sql = attach_sql(server.uri)
    with pytest.raises(SQLInterfaceError, match="runs one statement"):
        pl.sql(sql)
    with pytest.raises(SQLInterfaceError, match="does not allow"):
        pl.SQLContext(allow_file_reads=False).execute(sql)
    ctx = attached(server)
    for statement, what in [
        ("DROP TABLE c.ns.t", "DROP TABLE"),
        ("INSERT INTO c.ns.t VALUES (1)", "INSERT"),
        ("ALTER TABLE c.ns.t SET PARTITIONED BY (k)", "ALTER TABLE"),
    ]:
        with pytest.raises(SQLInterfaceError, match=f"{what} is not supported for"):
            ctx.execute(statement)
    with pytest.raises(
        SQLInterfaceError, match="'files' of catalog 'c' is not supported"
    ):
        ctx.execute('SELECT * FROM c.ns."t$files"')
    with pytest.raises(SQLInterfaceError, match="cannot be read as of a version"):
        ctx.execute('SELECT * FROM c.ns."t$refs" FOR VERSION AS OF 1')
    assert server.log == []


NO_EMPTY_VARIABLES = pytest.mark.skipif(
    sys.platform == "win32", reason="Windows removes a variable that is set to nothing"
)
ATTACH_DEFAULT = "ATTACH '' AS c (TYPE iceberg, CATALOG 'default')"


def test_token_goes_to_its_server_only(
    server: RestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.create(["ns", "t"], kv([1]))
    monkeypatch.setenv("POLARS_ICEBERG_REST_TOKEN", "unused")
    with rest_server(tmp_path / "other") as other:
        ctx = attached(server)
        assert keys(ctx, "SELECT k FROM c.ns.t") == [1]
        assert server.logins == [None, None]

        # Not through a proxy.
        for name in ["NO_PROXY", "no_proxy", "HTTP_PROXY", "ALL_PROXY", "all_proxy"]:
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("http_proxy", other.origin)
        server.logins.clear()
        ctx.execute(attach_sql(server.uri, how="OR REPLACE", token=SECRET))
        lf = ctx.execute("SELECT k FROM c.ns.t")
        assert lf.collect().item() == 1
        assert server.logins == [f"Bearer {SECRET}"] * 2
        assert SECRET not in lf.explain() + lf.explain(optimized=False) + repr(lf)

        server.on_request = lambda _: (307, {"Location": other.uri}, "")
        with pytest.raises(ComputeError, match="refers to another address"):
            ctx.execute("SELECT * FROM c.ns.t", eager=True)
        assert other.log == []


def test_default_catalog(server: RestServer, monkeypatch: pytest.MonkeyPatch) -> None:
    server.create(["ns", "t"], kv([1]))
    monkeypatch.setenv("POLARS_ICEBERG_REST_URI", server.uri)
    monkeypatch.setenv("POLARS_ICEBERG_REST_TOKEN", SECRET)
    monkeypatch.setenv("POLARS_ICEBERG_REST_WAREHOUSE", "w")
    ctx = pl.SQLContext()
    ctx.execute(ATTACH_DEFAULT)
    # With a warehouse in the statement, its variable is not read.
    monkeypatch.setenv("POLARS_ICEBERG_REST_WAREHOUSE", "")
    ctx.execute("ATTACH 'sql' AS d (TYPE iceberg, CATALOG 'default')")
    # The environment is read by `ATTACH` only.
    monkeypatch.setenv("POLARS_ICEBERG_REST_URI", "http://127.0.0.1:1")
    monkeypatch.setenv("POLARS_ICEBERG_REST_TOKEN", "new")
    monkeypatch.setenv("POLARS_ICEBERG_REST_WAREHOUSE", "new")
    assert keys(ctx, "SELECT k FROM c.ns.t") == [1]
    assert keys(ctx, "SELECT k FROM d.ns.t") == [1]
    assert server.take_log() == [CONFIG, T, "config?warehouse=sql", T]
    assert server.logins == [f"Bearer {SECRET}"] * 4


OAUTH2 = {
    "AUTHORIZATION_TYPE": "oauth2",
    "CLIENT_SECRET": SECRET,
    "OAUTH2_SERVER_URI": "https://l/t",
}


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"TOKEN": SECRET}, "address of the catalog in POLARS_ICEBERG_REST_URI"),
        ({"URI": f"http://h/?{SECRET}"}, "POLARS_ICEBERG_REST_URI: .* no query"),
        pytest.param(
            {"URI": ""},
            "POLARS_ICEBERG_REST_URI is set, but",
            marks=NO_EMPTY_VARIABLES,
        ),
        pytest.param(
            {"URI": "https://h", "TOKEN": ""},
            "POLARS_ICEBERG_REST_TOKEN is set, but",
            marks=NO_EMPTY_VARIABLES,
        ),
        pytest.param(
            {"URI": "https://h", "WAREHOUSE": ""},
            "_WAREHOUSE is set, but",
            marks=NO_EMPTY_VARIABLES,
        ),
        ({"URI": "http://h", "TOKEN": SECRET}, "POLARS_ICEBERG_REST_ALLOW_HTTP=true"),
        ({"URI": "https://h", "CLIENT_SECRET": SECRET}, "needs AUTHORIZATION_TYPE"),
        (
            {"URI": "https://h/c", **OAUTH2, "OAUTH2_SERVER_URI": None},
            "often https://h/c/v1/oauth/tokens",
        ),
        ({"URI": "https://h", **OAUTH2, "CLIENT_SECRET": None}, "the client secret in"),
        ({"URI": "https://h", **OAUTH2, "TOKEN": SECRET}, "cannot be combined with"),
        (
            {"URI": "https://h", **OAUTH2, "OAUTH2_SERVER_URI": f"https://{SECRET}@l"},
            "_OAUTH2_SERVER_URI: .* no user info",
        ),
        (
            {"URI": "https://h", **OAUTH2, "OAUTH2_SERVER_URI": "http://l/t"},
            "plain http to http://l/t",
        ),
    ],
)
@pytest.mark.usefixtures("server")
def test_refused_environment(
    env: dict[str, str | None], message: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, value in env.items():
        if value is None:
            continue
        monkeypatch.setenv(f"POLARS_ICEBERG_REST_{name}", value)
    with pytest.raises(SQLInterfaceError, match=message) as info:
        pl.SQLContext().execute(ATTACH_DEFAULT)
    assert SECRET not in str(info.value)


def test_token_over_http(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("POLARS_ICEBERG_REST_ALLOW_HTTP", raising=False)
    for host in ["localhost:1", "127.0.0.2", "[::1]:1"]:
        pl.SQLContext().execute(attach_sql(f"http://{host}", token=SECRET))
    for host in ["localhost.example", "127.0.0.1.example", "10.0.0.1"]:
        with pytest.raises(SQLInterfaceError, match="over plain http"):
            pl.SQLContext().execute(attach_sql(f"http://{host}", token=SECRET))
    monkeypatch.setenv("POLARS_ICEBERG_REST_ALLOW_HTTP", "true")
    pl.SQLContext().execute(attach_sql("http://10.0.0.1", token=SECRET))


def test_catalogs_with_other_tokens_share_nothing(server: RestServer) -> None:
    server.create(["ns", "t"], kv([1]))
    ctx = pl.SQLContext()
    for name, token in [("a", "x"), ("b", "y"), ("c", "x")]:
        ctx.execute(attach_sql(server.uri, name, token=token))
    sql = """
        SELECT k FROM a.ns.t JOIN b.ns.t AS t2 USING (k) JOIN c.ns.t AS t3 USING (k)
    """
    assert keys(ctx, sql) == [1]
    requests = zip(map(str, server.logins), server.take_log(), strict=True)
    assert sorted(requests) == [
        (f"Bearer {token}", request) for token in "xy" for request in (CONFIG, T)
    ]

    # At scope exit, a catalog with another token is not the one that was the default.
    ctx.execute("USE a.ns")
    with ctx:
        ctx.execute(attach_sql(server.uri, "a", how="OR REPLACE", token="y"))
    with pytest.raises(SQLInterfaceError, match="'t' was not found"):
        ctx.execute("SELECT * FROM t", eager=True)


def test_login_required(server: RestServer) -> None:
    # The type holds the token.
    server.on_request = lambda _: error(401, SECRET)
    ctx = attached(server)
    with pytest.raises(ComputeError, match="requires a login") as e:
        ctx.execute("SELECT * FROM c.ns.t", eager=True)
    assert "the option TOKEN, POLARS_ICEBERG_REST_TOKEN, or" in str(e.value)

    ctx.execute(attach_sql(server.uri, "e", token=SECRET))
    with pytest.raises(
        ComputeError, match=r"refuses the token, .* \(status 401 of"
    ) as e:
        ctx.execute("SELECT * FROM e.ns.t", eager=True)
    assert SECRET not in str(e.value)


def test_aws_profile_through_boto3(
    s3: CountingS3,  # noqa: F811
    server: RestServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in [name for name in os.environ if name.startswith("AWS_")]:
        monkeypatch.delenv(name)
    server.warehouse = f"s3://{uuid.uuid4().hex}"
    s3.client.create_bucket(Bucket=server.warehouse.removeprefix("s3://"))
    server.catalog.properties |= {
        "s3.endpoint": s3.endpoint,
        "s3.region": "us-east-1",
        "s3.access-key-id": "writer",
        "s3.secret-access-key": "x",
        # The test server cannot read the uploads of PyArrow.
        "py-io-impl": "pyiceberg.io.fsspec.FsspecFileIO",
    }
    server.create(["ns", "t"], kv([1, 2]))

    # The keys of a profile that only boto3 reads.
    keys_of_profile = {"Version": 1, "AccessKeyId": "profile", "SecretAccessKey": "x"}
    credentials = tmp_path / "credentials.json"
    credentials.write_text(json.dumps(keys_of_profile))
    program = f"print(open('{credentials.as_posix()}').read())"
    config = tmp_path / "config"
    config.write_text(
        f"[profile p]\nregion = us-east-1\nendpoint_url = {s3.endpoint}\n"
        f'credential_process = "{sys.executable}" -c "{program}"\n'
    )
    monkeypatch.setenv("AWS_CONFIG_FILE", str(config))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "absent"))
    monkeypatch.setenv("AWS_PROFILE", "p")
    monkeypatch.setenv("POLARS_CREDENTIAL_PROVIDER_BUILDER_CACHE_SIZE", "0")

    # The files that the profile reads.
    read: list[str] = []

    def on_request(environ: dict[str, Any]) -> None:
        if "Credential=profile/" in environ.get("HTTP_AUTHORIZATION", ""):
            read.append(environ["PATH_INFO"].rsplit(".", 1)[-1])

    s3.on_request = on_request
    sql = "SELECT k FROM c.ns.t"
    assert keys(attached(server), sql) == [1, 2]
    assert set(read) == {"avro", "parquet"}
    # The next statement has the manifests in its cache.
    read.clear()
    assert keys(attached(server), sql) == [1, 2]
    assert set(read) == {"parquet"}

    with pl.Config() as config_context:
        config_context.set_default_credential_provider(None)
        with pytest.raises(ComputeError, match="`credential_process`"):
            keys(attached(server), sql)


def check_signature(url: str, headers: dict[str, str], key: str, secret: str) -> None:
    from botocore.auth import SigV4Auth
    from botocore.awsrequest import AWSRequest
    from botocore.credentials import Credentials

    scope, signed, signature = re.findall(r"=([^,]+)", headers["authorization"])
    key_id, _, region, service, _ = scope.split("/")
    assert (key_id, region, service) == (key, "eu-west-1", "glue")
    assert "accept" in signed.split(";")
    delegation = "x-iceberg-access-delegation"
    assert (delegation in signed) == (delegation in headers) == ("/tables/" in url)
    request = AWSRequest(
        "GET", url, headers={name: headers[name] for name in signed.split(";")}
    )
    request.context["timestamp"] = headers["x-amz-date"]
    auth = SigV4Auth(Credentials(key, secret), service, region)
    text = auth.string_to_sign(request, auth.canonical_request(request))
    assert auth.signature(text, request) == signature


def test_sigv4(server: RestServer, monkeypatch: pytest.MonkeyPatch) -> None:
    server.create(["a b", "c", "x/%é"], kv([1]))
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", SECRET)
    monkeypatch.setenv("AWS_SESSION_TOKEN", "token")
    options = "AUTHORIZATION_TYPE 'SigV4', SIGV4_SERVICE 'glue'"
    ctx = pl.SQLContext()
    ctx.execute(
        f"ATTACH 'arn:x/y z' AS c (TYPE iceberg, URI '{server.uri}', {options}, "
        "SIGV4_REGION 'eu-west-1')"
    )
    # The same, from the environment. An option wins.
    monkeypatch.setenv("POLARS_ICEBERG_REST_URI", server.uri)
    monkeypatch.setenv("POLARS_ICEBERG_REST_SIGV4_SERVICE", "other")
    monkeypatch.setenv("POLARS_ICEBERG_REST_SIGV4_REGION", "eu-west-1")
    ctx.execute(f"ATTACH 'arn:x/y z' AS d (TYPE iceberg, CATALOG 'default', {options})")
    sql = 'SELECT k FROM c."a b".c."x/%é" JOIN d."a b".c."x/%é" AS d USING (k)'
    lf = ctx.execute(sql)
    assert lf.collect().item() == 1
    assert SECRET not in lf.explain() + lf.explain(optimized=False) + repr(lf)
    # One catalog: two requests.
    assert len(server.log) == 2
    for uri, headers in zip(server.log, server.headers, strict=True):
        assert headers["x-amz-security-token"] == "token"
        check_signature(server.origin + uri, headers, "key", SECRET)
    server.log.clear()
    server.headers.clear()
    assert ctx.execute('SHOW SCHEMAS IN c."a b"', eager=True)["schema_name"].to_list()
    for uri, headers in zip(server.log, server.headers, strict=True):
        check_signature(server.origin + uri, headers, "key", SECRET)

    server.on_request = lambda _: error(403, "key")
    with pytest.raises(ComputeError, match="denies access to this table") as e:
        ctx.execute(sql, eager=True)
    assert "service 'glue' in 'eu-west-1'" in str(e.value)
    assert "ATTACH OR REPLACE" not in str(e.value)
    # Another key may be of another account.
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "new")
    with pytest.raises(ComputeError, match="again with ATTACH OR REPLACE"):
        ctx.execute(sql, eager=True)
    assert not any("=new/" in (login or "") for login in server.logins)
    # A type in SQL leaves out the token and the other variables.
    server.on_request = None
    monkeypatch.setenv("POLARS_ICEBERG_REST_AUTHORIZATION_TYPE", "sigv4")
    monkeypatch.setenv("POLARS_ICEBERG_REST_TOKEN", SECRET)
    ctx.execute(
        "ATTACH 'w' AS e (TYPE iceberg, CATALOG 'default', AUTHORIZATION_TYPE 'none')"
    )
    sql = 'SELECT k FROM e."a b".c."x/%é"'
    assert ctx.execute(sql, eager=True).item() == 1
    assert server.logins[-1] is None
    with pytest.raises(SQLInterfaceError, match="TOKEN or POLARS_ICEBERG_REST_TOKEN"):
        ctx.execute("ATTACH 'w' AS f (TYPE iceberg, CATALOG 'default')")
    # An option in SQL needs no type there.
    monkeypatch.delenv("POLARS_ICEBERG_REST_TOKEN")
    ctx.execute(
        "ATTACH 'w' AS f (TYPE iceberg, CATALOG 'default', SIGV4_REGION 'us-east-1')"
    )
    assert ctx.execute(sql.replace("e.", "f.", 1), eager=True).item() == 1
    assert "/us-east-1/other/" in str(server.logins[-1])


def test_sigv4_signs_each_try(
    server: RestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.create(["ns", "t"], kv([1]))
    # The keys of a profile that only boto3 reads.
    credentials = tmp_path / "credentials.json"
    credentials.write_text(
        json.dumps({"Version": 1, "AccessKeyId": "key", "SecretAccessKey": SECRET})
    )
    program = f"print(open('{credentials.as_posix()}').read())"
    config = tmp_path / "config"
    config.write_text(
        f'[profile p]\ncredential_process = "{sys.executable}" -c "{program}"\n'
    )
    monkeypatch.setenv("AWS_CONFIG_FILE", str(config))
    monkeypatch.setenv("AWS_PROFILE", "p")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "")  # As if not set.
    monkeypatch.setenv("AWS_SKIP_SIGNATURE", "true")  # Only for S3.
    ctx = pl.SQLContext()
    ctx.execute(
        f"ATTACH 'w' AS c (TYPE iceberg, URI '{server.uri}', AUTHORIZATION_TYPE "
        "'sigv4', SIGV4_SERVICE 'glue', SIGV4_REGION 'eu-west-1')"
    )
    # Never with another login.
    for name in ["AWS_PROFILE", "AWS_ACCESS_KEY_ID"]:
        with monkeypatch.context() as patch:
            patch.setenv(name, "other")
            with pytest.raises(ComputeError, match="another AWS login than at ATTACH"):
                keys(ctx, "SELECT k FROM c.ns.t")
    assert server.log == []
    monkeypatch.delenv("AWS_ACCESS_KEY_ID")

    def on_request(uri: str) -> tuple[int, dict[str, str], str] | None:
        if len(server.log) == 1:
            return error(503, "X")
        if "moved" not in uri and "config" in uri:
            return 307, {"Location": f"{uri}&moved=1"}, ""
        return None

    server.on_request = on_request
    assert keys(ctx, "SELECT k FROM c.ns.t") == [1]
    assert len(server.log) == 4
    for uri, headers in zip(server.log, server.headers, strict=True):
        check_signature(server.origin + uri, headers, "key", SECRET)
    # A refusal looks for other keys.
    new = {"Version": 1, "AccessKeyId": "new", "SecretAccessKey": SECRET}
    credentials.write_text(json.dumps(new))
    server.on_request = lambda _: (
        error(419, "X") if "=key/" in (server.logins[-1] or "") else None
    )
    assert keys(ctx, "SELECT k FROM c.ns.t") == [1]
    before, after = server.logins[-2:]
    assert "=key/" in (before or "")
    assert "=new/" in (after or "")
    check_signature(server.origin + server.log[-1], server.headers[-1], "new", SECRET)
    # It tells when that fails.
    credentials.unlink()
    server.on_request = lambda _: error(403, "X")
    with pytest.raises(ComputeError, match="Loading them again failed"):
        keys(ctx, "SELECT k FROM c.ns.t")


@pytest.mark.parametrize(
    "source", ["c.ns.t", "scanned", 'c.ns."t$snapshots"', "c.ns.u"]
)
def test_merge_source_reads_target(
    server: RestServer, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    from pyiceberg.exceptions import ValidationException

    from polars.io.iceberg._sink import IcebergSinkState

    target = server.create(["ns", "t"], kv([1, 3]))
    server.create(["ns", "u"], kv([1, 3]))
    with target.transaction() as tx:
        tx.set_properties({"write.merge.mode": "merge-on-read"})
    ctx = attached(server).register_catalog("lake", server.catalog)
    # opened before the statement
    scanned = ctx.execute("SELECT k FROM c.ns.t", eager=False)
    scanned.collect()
    ctx.register("scanned", scanned)

    commit = IcebergSinkState.commit

    def commit_after_delete(self: IcebergSinkState, files: Any) -> Any:
        monkeypatch.setattr(IcebergSinkState, "commit", commit)
        server.catalog.load_table("ns.t").delete()
        return commit(self, files)

    monkeypatch.setattr(IcebergSinkState, "commit", commit_after_delete)
    column = "snapshot_id" if "$" in source else "k"
    merge = (
        f"MERGE INTO lake.ns.t AS t USING (SELECT {column} + 10 AS k FROM {source}) AS s "
        "ON t.k = s.k WHEN NOT MATCHED THEN INSERT VALUES (s.k)"
    )
    if source == "c.ns.u":
        ctx.execute(merge)
        assert keys(ctx, "SELECT k FROM lake.ns.t") == [11, 13]
    else:
        with pytest.raises(ValidationException, match="source of the MERGE reads"):
            ctx.execute(merge)
        assert keys(ctx, "SELECT k FROM lake.ns.t") == []


def token(text: str, expires_in: Any) -> tuple[int, dict[str, str], str]:
    return 200, {}, json.dumps({"access_token": text, "expires_in": expires_in})


def test_oauth2(
    server: RestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.create(["ns", "t"], kv([1]))
    secret = f"{SECRET}/+& é"
    for name, value in {
        "URI": server.uri,
        "TOKEN": "unused",
        "SIGV4_REGION": "unused",
        "CLIENT_ID": "me",
        "CLIENT_SECRET": secret,
        "OAUTH2_SCOPE": "a:b c",
    }.items():
        monkeypatch.setenv(f"POLARS_ICEBERG_REST_{name}", value)
    attach = f"ATTACH OR REPLACE {ATTACH_OAUTH2}"
    sql = "SELECT k FROM c.ns.t"

    with rest_server(tmp_path / "login") as login:
        monkeypatch.setenv(
            "POLARS_ICEBERG_REST_OAUTH2_SERVER_URI", f"{login.uri}/t/?p={SECRET}"
        )

        def log_in(expires_in: Any = 3600) -> None:
            login.on_request = lambda _: token(f"t{len(login.forms)}", expires_in)

        def logins() -> list[str | None]:
            found, server.logins = server.logins, []
            return found

        log_in()
        ctx = pl.SQLContext()
        ctx.execute(attach)
        assert login.forms == []
        lf = ctx.execute(sql)
        assert lf.collect().item() == 1
        assert SECRET not in lf.explain() + lf.explain(optimized=False) + repr(lf)
        assert login.log == [f"/catalog/t/?p={SECRET}"]
        assert login.logins == [None]
        assert login.forms == [
            {
                "grant_type": "client_credentials",
                "client_id": "me",
                "client_secret": secret,
                "scope": "a:b c",
            }
        ]
        assert logins() == ["Bearer t1"] * 2

        # One new token after a refusal.
        server.on_request = lambda _: (
            error(401, "t1") if server.logins[-1] == "Bearer t1" else None
        )
        assert keys(ctx, sql) == [1]
        assert logins() == ["Bearer t1", "Bearer t2"]
        server.on_request = lambda _: error(401, "t3")
        with pytest.raises(ComputeError, match="refuses the token of the") as e:
            ctx.execute(sql, eager=True)
        assert logins() == ["Bearer t2", "Bearer t3"]
        assert "t3" not in str(e.value)

        # Also for a token that the same request got.
        log_in(None)
        ctx.execute(attach)
        server.on_request = lambda _: (
            error(401, "t4") if server.logins[-1] == "Bearer t4" else None
        )
        assert keys(ctx, sql) == [1]
        assert logins() == ["Bearer t4"] + ["Bearer t5"] * 2

        # A server that sends 0 does not tell the lifetime.
        server.on_request = None
        log_in("0")
        ctx.execute(attach)
        assert keys(ctx, sql) == [1]
        assert logins() == ["Bearer t6"] * 2

        # A token without time left is renewed for the next request.
        server.on_request = None
        log_in("0.000001")
        monkeypatch.delenv("POLARS_ICEBERG_REST_CLIENT_ID")
        monkeypatch.delenv("POLARS_ICEBERG_REST_OAUTH2_SCOPE")
        ctx.execute(attach)
        assert keys(ctx, sql) == [1]
        assert logins() == ["Bearer t7", "Bearer t8"]
        assert login.forms[-1].keys() == {"grant_type", "client_secret"}

        # The answer of a login server is not shown, except for the code.
        body = {"error": "invalid_scope", "error_description": secret}
        login.on_request = lambda _: (400, {}, json.dumps(body))
        with pytest.raises(
            ComputeError, match=r"refuses the login \(status 400 invalid_scope\)"
        ) as e:
            ctx.execute(sql, eager=True)
        assert SECRET not in str(e.value)
        assert "POLARS_ICEBERG_REST_OAUTH2_SCOPE" in str(e.value)
        # The body is cut off.
        login.on_request = lambda _: (400, {"Content-Length": "9"}, "")
        with pytest.raises(ComputeError, match=r"refuses the login \(status 400\)"):
            ctx.execute(sql, eager=True)
        login.on_request = lambda _: (307, {"Location": server.origin}, "")
        with pytest.raises(ComputeError, match="redirects to another address"):
            ctx.execute(sql, eager=True)
        body = {"access_token": "x", "token_type": "mac"}
        login.on_request = lambda _: (200, {}, json.dumps(body))
        with pytest.raises(ComputeError, match="sends no token"):
            ctx.execute(sql, eager=True)
        login.on_request = lambda _: token(f"{SECRET}\n", 1)
        with pytest.raises(ComputeError, match="sends no token") as e:
            ctx.execute(sql, eager=True)
        assert SECRET not in str(e.value)
        assert server.forms == []

        # Another type in SQL leaves the variables out.
        ctx.execute(attach.replace("oauth2", "none"))
        assert keys(ctx, sql) == [1]
        assert logins() == [None, None]


METADATA_TABLES = ["snapshots", "history", "refs", "metadata_log_entries"]


def history_table(server: RestServer) -> Any:
    """A table with a branch, a tag and an expired snapshot."""
    tbl = server.create(["ns", "t"], kv([1]))
    expired = tbl.current_snapshot().snapshot_id
    tbl.append(kv([2]))
    tagged = tbl.current_snapshot().snapshot_id
    with tbl.update_schema() as update:
        update.add_column("v", StringType())
    tbl.append(pa.table({"k": pa.array([3], pa.int64()), "v": ["x"]}))
    tbl.manage_snapshots().create_branch(tagged, "audit").create_tag(
        tagged, "v1", max_ref_age_ms=1000
    ).commit()
    tbl.maintenance.expire_snapshots().by_id(expired).commit()
    return server.catalog.load_table(("ns", "t"))


def test_metadata_tables(server: RestServer, capfd: pytest.CaptureFixture[str]) -> None:
    tbl = history_table(server)
    ctx = attached(server)
    for name in METADATA_TABLES:
        sql = f'SELECT * FROM c.ns."t${name}"'
        schema = ctx.execute(sql).collect_schema()
        assert server.log == []
        expect = pl.from_arrow(getattr(tbl.inspect, name)())
        assert isinstance(expect, pl.DataFrame)
        with pl.Config(verbose=True):
            out = ctx.execute(sql, eager=True)
        log = f"metadata table: {name}, load: catalog, read: host"
        assert log in capfd.readouterr().err
        assert out.schema == schema
        if name == "metadata_log_entries":
            assert out["file"][-1].endswith("/metadata/gone.metadata.json")
            out = out.with_columns(
                file=pl.Series([*out["file"][:-1], expect["file"][-1]])
            )
        assert_frame_equal(out, expect)
        assert server.take_log() == ([CONFIG, T] if name == "snapshots" else [T])

    # Explicit nulls.
    entries = 'SELECT * FROM c.ns."t$metadata_log_entries"'
    metadata = json.loads(tbl.metadata.model_dump_json())
    metadata["snapshots"][-1]["sequence-number"] = None
    metadata["snapshots"][-1]["summary"]["operation"] = None
    del metadata["snapshots"][0]["sequence-number"]
    server.table = {"metadata-location": None, "metadata": metadata}
    out = ctx.execute(entries, eager=True)
    files = [entry["metadata-file"] for entry in metadata["metadata-log"]]
    assert out["file"].to_list() == [*files, None]
    assert out["latest_sequence_number"][-1] is None
    assert 0 in out["latest_sequence_number"]
    out = ctx.execute('SELECT operation FROM c.ns."t$snapshots"', eager=True)
    assert out["operation"].to_list() == ["append", None]
    del metadata["snapshot-log"][-1]["timestamp-ms"]
    for invalid, field in [
        ({"format-version": 2}, "location"),
        (metadata, "timestamp-ms"),
    ]:
        server.table = {"metadata": invalid}
        with pytest.raises(ComputeError, match=f"missing field `{field}`"):
            ctx.execute(entries, eager=True)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"current-snapshot-id": 1, "refs": {}}, "current snapshot 1 not found"),
        ({"current-snapshot-id": None}, "main is not the current snapshot"),
        (
            {"refs": {"x": {"snapshot-id": 1, "type": "y"}}},
            "'x' is not a branch or tag",
        ),
    ],
)
def test_metadata_tables_of_invalid_metadata(
    server: RestServer, change: dict[str, Any], message: str
) -> None:
    metadata = json.loads(history_table(server).metadata.model_dump_json())
    server.table = {"metadata": metadata | change}
    ctx = attached(server)
    for name in METADATA_TABLES:
        with pytest.raises(ComputeError, match=message):
            ctx.execute(f'SELECT * FROM c.ns."t${name}"', eager=True)
    with pytest.raises(ComputeError):
        ctx.execute("SELECT * FROM c.ns.t", eager=True)


def test_metadata_log_entries_of_expired_history(server: RestServer) -> None:
    tbl = server.create(["ns", "t"], kv([1]))
    for i in [2, 3]:
        tbl.append(kv([i]))
    first, expired, current = [s.snapshot_id for s in tbl.metadata.snapshots]
    tbl.maintenance.expire_snapshots().by_id(expired).commit()
    tbl = server.catalog.load_table(("ns", "t"))
    ctx = attached(server)
    sql = 'SELECT latest_snapshot_id AS id FROM c.ns."t$metadata_log_entries"'
    ids = ctx.execute(sql, eager=True)["id"].to_list()
    assert ids == tbl.inspect.metadata_log_entries()["latest_snapshot_id"].to_pylist()
    assert ids[-4:] == [first, first, current, current]
    # The snapshot log is optional.
    metadata = json.loads(tbl.metadata.model_dump_json())
    del metadata["snapshot-log"]
    server.table = {"metadata": metadata}
    ids = ctx.execute(sql, eager=True)["id"].to_list()
    assert ids[-3:] == [None, None, current]


def test_table_name_with_dollar_sign(server: RestServer) -> None:
    server.create(["ns", "a$b"], kv([1]))
    ctx = attached(server)
    assert keys(ctx, 'SELECT k FROM c.ns."a$b"') == [1]
    assert ctx.execute('SELECT * FROM c.ns."a$b$refs"', eager=True).height == 1


def test_metadata_tables_on_one_thread(server: RestServer) -> None:
    server.create(["ns", "t"], kv([1]))
    code = f"""
import polars as pl

ctx = pl.SQLContext()
ctx.execute({attach_sql(server.uri)!r})
sql = 'SELECT name FROM c.ns."t$refs" JOIN c.ns."t$history" USING (snapshot_id)'
print(ctx.execute(sql).collect(engine="in-memory").rows())
"""
    # A deadlock is a timeout.
    out = subprocess.check_output(
        [sys.executable, "-c", code],
        env={**os.environ, "POLARS_MAX_THREADS": "1"},
        timeout=60,
    )
    assert out.split() == [b"[('main',)]"]


def test_metadata_tables_share_the_lookup(server: RestServer) -> None:
    tbl = history_table(server)
    ctx = attached(server)
    sql = """
        SELECT
          (SELECT count(*) FROM c.ns.t) AS n,
          (SELECT count(*) FROM c.ns."t$snapshots") AS s,
          (SELECT count(*) FROM c.ns."t$history" WHERE is_current_ancestor) AS h,
          (SELECT name FROM c.ns."t$REFS" WHERE snapshot_id < 0 OR "type" = 'TAG') AS r,
          (SELECT snapshot_id FROM c.ns."t$snapshots" LIMIT 1) AS f
    """
    row = ctx.execute(sql, eager=True).row(0)
    snapshots = [s.snapshot_id for s in tbl.snapshots()]
    ancestors = tbl.inspect.history()["is_current_ancestor"].to_pylist()
    assert row == (3, 2, sum(ancestors), "v1", snapshots[0])
    assert server.take_log() == [CONFIG, T]
    # A filter on a column that is not selected.
    out = ctx.execute(
        'SELECT name FROM c.ns."t$refs" WHERE max_reference_age_in_ms = 1000',
        eager=True,
    )
    assert out["name"].to_list() == ["v1"]
    assert ctx.execute("DESCRIBE c.ns.t", eager=True)["column_name"].to_list() == [
        "k",
        "v",
    ]
    assert ctx.execute('DESCRIBE c.ns."t$history"', eager=True)[
        "column_name"
    ].to_list() == [
        "made_current_at",
        "snapshot_id",
        "parent_id",
        "is_current_ancestor",
    ]


def test_show(server: RestServer) -> None:
    server.create(["ns", "b"], kv([1]))
    server.create(["ns", "a"], kv([1]))
    server.create(["ns", "sub", "t"], kv([1]))
    server.create(["ns", "sub", "deeper", "t"], kv([1]))
    server.create(["other", "t"], kv([1]))
    server.catalog.create_namespace(("empty",))
    server.page_size = 1
    ctx = attached(server)

    def names(sql: str) -> list[Any]:
        return ctx.execute(sql, eager=True).rows()

    assert names("SHOW TABLES IN c.ns") == [("a",), ("b",)]
    assert server.take_log() == [
        CONFIG,
        "namespaces/ns/tables",
        "namespaces/ns/tables?pageToken=1",
    ]
    assert names("SHOW TABLES IN c.ns LIKE 'a%'") == [("a",)]
    assert names("SHOW TABLES IN c.ns.sub") == [("t",)]
    assert names("SHOW TABLES IN c.empty") == []
    assert names("SHOW SCHEMAS IN c") == [
        ("c", "empty", False),
        ("c", "ns", False),
        ("c", "other", False),
    ]
    server.take_log()
    ctx.execute("USE c.ns.sub")
    assert names("SHOW SCHEMAS IN c.ns ILIKE 'SUB'") == [("c", "sub", True)]
    assert server.take_log() == ["namespaces?parent=ns"]
    assert names("SHOW SCHEMAS IN c.ns.sub") == [("c", "deeper", False)]
    assert server.take_log() == ["namespaces?parent=ns%1Fsub"]
    assert names("SHOW SCHEMAS IN c.empty") == []
    ctx.execute(attach_sql(server.uri, "d"))
    out = ctx.execute("SHOW SCHEMAS LIKE 'o%'", eager=True)
    assert out.rows() == [("c", "other", False), ("d", "other", False)]
    for sql in ["SHOW TABLES IN c.nope", "SHOW SCHEMAS IN c.nope"]:
        with pytest.raises(
            SQLInterfaceError, match="catalog 'c' has no namespace 'nope'"
        ):
            ctx.execute(sql)
    with pytest.raises(SQLInterfaceError, match="not supported in a SHOW statement"):
        ctx.execute("SHOW TABLES IN c.ns", params=[1])
    # Another 404 is not a missing schema.
    for kind, request in [
        ("NoSuchWarehouseException", "/tables"),
        ("NoSuchNamespaceException", "pageToken"),
    ]:
        answer = error(404, kind)
        server.on_request = lambda uri, a=answer, r=request: a if r in uri else None
        with pytest.raises(ComputeError, match=rf"not found \(status 404 {kind} of"):
            ctx.execute("SHOW TABLES IN c.ns")


def test_show_repeated_page_token(server: RestServer) -> None:
    server.create(["ns", "t"], kv([1]))
    server.on_request = lambda uri: (
        (200, {}, '{"identifiers": [], "next-page-token": "x"}')
        if "/tables" in uri
        else None
    )
    with pytest.raises(ComputeError, match="repeats a page of its listing"):
        attached(server).execute("SHOW TABLES IN c.ns")
    assert server.take_log() == [
        CONFIG,
        "namespaces/ns/tables",
        "namespaces/ns/tables?pageToken=x",
    ]


def test_show_with_registered_catalog(server: RestServer, tmp_path: Path) -> None:
    server.create(["ns", "t"], kv([1]))
    with rest_server(tmp_path / "lake") as lake:
        lake.create(["lns", "t"], kv([1]))
        ctx = attached(server)
        ctx.register_catalog("lake", lake.catalog)
        with pytest.raises(
            SQLInterfaceError, match=r"write `SHOW SCHEMAS IN <catalog>`"
        ):
            ctx.execute("SHOW SCHEMAS")
        out = ctx.execute("SHOW SCHEMAS IN c", eager=True)
        assert out.rows() == [("c", "ns", False)]
        assert ctx.execute("SHOW TABLES IN c.ns", eager=True).rows() == [("t",)]
        out = ctx.execute("SHOW SCHEMAS IN lake", eager=True)
        assert out.rows() == [("lake", "lns", False)]


def test_versions(server: RestServer) -> None:
    tbl = server.create(["ns", "t"], kv([1]))
    first = tbl.current_snapshot()
    tbl.append(kv([2]))
    tbl.manage_snapshots().create_tag(first.snapshot_id, "v1").commit()
    tbl.manage_snapshots().create_branch(first.snapshot_id, "audit").commit()
    with tbl.update_schema() as update:
        update.add_column("v", StringType())
    tbl.append(pa.table({"k": pa.array([3], pa.int64()), "v": ["x"]}))
    tbl = server.catalog.load_table(("ns", "t"))
    then = datetime.fromtimestamp(
        tbl.metadata.metadata_log[-1].timestamp_ms / 1000, tz=UTC
    )
    ctx = attached(server)

    def path(**version: Any) -> pl.LazyFrame:
        return pl.scan_iceberg(tbl.metadata_location, **version)

    versions: list[tuple[str, dict[str, Any]]] = [
        ("FOR VERSION AS OF 'v1'", {"ref": "v1"}),
        ("FOR VERSION AS OF 'audit'", {"ref": "audit"}),
        ("FOR VERSION AS OF 'main'", {"ref": "main"}),
        (f"FOR TIMESTAMP AS OF '{then.isoformat()}'", {"as_of": then}),
        (f"FOR VERSION AS OF {first.snapshot_id}", {"snapshot_id": first.snapshot_id}),
    ]
    for clause, version in versions:
        out = ctx.execute(f"SELECT * FROM c.ns.t {clause}", eager=True)
        assert_frame_equal(out, path(**version).collect(), check_row_order=False)
    # One lookup for all versions in a statement.
    server.take_log()
    sql = f"""
        SELECT (SELECT count(*) FROM c.ns.t FOR VERSION AS OF 'v1') AS a,
               (SELECT count(*) FROM c.ns.t FOR TIMESTAMP AS OF '{then.isoformat()}') AS b,
               (SELECT count(*) FROM c.ns.t) AS n
    """
    assert ctx.execute(sql, eager=True).row(0) == (1, 2, 3)
    assert server.take_log() == [T]
    errors: list[tuple[str, dict[str, Any]]] = [
        ("FOR VERSION AS OF 'nope'", {"ref": "nope"}),
        ("FOR TIMESTAMP AS OF '2000-01-01'", {"as_of": datetime(2000, 1, 1)}),
        ("FOR VERSION AS OF 1", {"snapshot_id": 1}),
    ]
    for clause, version in errors:
        with pytest.raises(InvalidOperationError) as attached_error:
            ctx.execute(f"SELECT * FROM c.ns.t {clause}", eager=True)
        # The same text, as a `ValueError`.
        with pytest.raises(ValueError) as path_error:
            path(**version).collect()
        message = str(path_error.value).splitlines()[0][:40]
        assert message in str(attached_error.value)
        assert "catalog table 'c.ns.t'" in str(attached_error.value)


ATTACH_PROD = "ATTACH '' AS p (TYPE iceberg, CATALOG 'prod')"


def test_catalogs_file(
    server: RestServer,
    catalogs_file: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server.create(["ns", "t"], kv([1]))
    # The variables are not for the entries.
    monkeypatch.setenv("POLARS_ICEBERG_REST_TOKEN", "unused")
    monkeypatch.setenv("PROD_SECRET", SECRET)
    monkeypatch.delenv("UNSET_TOKEN", raising=False)
    with (
        rest_server(tmp_path / "other") as other,
        rest_server(tmp_path / "login") as login,
    ):
        other.create(["ns", "t"], kv([2]))
        login.on_request = lambda _: token("t1", 3600)
        catalogs_file.write_text(
            f"""
[prod]
uri = "{server.uri}"
warehouse = "w"
authorization_type = "oauth2"
oauth2_server_uri = "{login.uri}/tokens"
client_secret = {{ env = "PROD_SECRET" }}
oauth2_scope = "read"

[dev]
uri = "{other.uri}"
token = "dev"

[anon]
uri = "{other.uri}"
token = {{ env = "UNSET_TOKEN" }}
"""
        )
        ctx = pl.SQLContext()
        ctx.execute(ATTACH_PROD)
        ctx.execute("ATTACH 'x' AS d (TYPE iceberg, CATALOG 'dev')")
        # SQL wins, and a secret of another login is not read.
        ctx.execute(
            "ATTACH 'y' AS a (TYPE iceberg, CATALOG 'anon', AUTHORIZATION_TYPE 'none')"
        )
        # The file is read by `ATTACH` only.
        catalogs_file.write_text("[broken")
        monkeypatch.setenv("PROD_SECRET", "new")
        sql = """
            SELECT k FROM p.ns.t UNION ALL SELECT k FROM d.ns.t
            UNION ALL SELECT k FROM a.ns.t
        """
        assert keys(ctx, sql) == [1, 2, 2]
        assert server.take_log() == [CONFIG, T]
        assert sorted(other.take_log()) == sorted(
            ["config?warehouse=x", T, "config?warehouse=y", T]
        )
        assert server.logins == ["Bearer t1"] * 2
        assert sorted(map(str, other.logins)) == ["Bearer dev"] * 2 + ["None"] * 2
        (form,) = login.forms
        assert (form["client_secret"], form["scope"]) == (SECRET, "read")
        # A name that is taken reads nothing, but the options are checked.
        attach = ATTACH_PROD.replace("ATTACH", "ATTACH IF NOT EXISTS")
        ctx.execute(attach)
        for options, message in [
            (", TOKEN 's3cr3t'", "cannot be combined"),
            (", ACCESS_DELEGATION_MODE 'x'", "takes 'vended_credentials'"),
        ]:
            with pytest.raises(SQLInterfaceError, match=message):
                ctx.execute(attach.replace("'prod'", f"'prod'{options}"))
        with pytest.raises(SQLInterfaceError, match="needs SIGV4_SERVICE"):
            ctx.execute(f"ATTACH IF NOT EXISTS '' AS p {LOGIN} 'sigv4')")


def test_default_catalog_of_file(
    server: RestServer, catalogs_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.create(["ns", "t"], kv([1]))
    catalogs_file.write_text(f'[default]\nuri = "{server.uri}"\nwarehouse = "w"\n')
    monkeypatch.setenv("POLARS_ICEBERG_REST_WAREHOUSE", "unused")
    ctx = pl.SQLContext()
    ctx.execute(ATTACH_DEFAULT)
    assert keys(ctx, "SELECT k FROM c.ns.t") == [1]
    assert server.take_log() == [CONFIG, T]

    # With the variable, the file is not read.
    catalogs_file.write_text("[broken")
    monkeypatch.setenv("POLARS_ICEBERG_REST_URI", server.uri)
    ctx.execute(ATTACH_DEFAULT.replace("ATTACH", "ATTACH OR REPLACE"))
    assert keys(ctx, "SELECT k FROM c.ns.t") == [1]
    assert server.take_log() == ["config?warehouse=unused", T]


def test_catalogs_file_over_http(
    catalogs_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def attach(entry: str) -> None:
        catalogs_file.write_text(f"[prod]\n{entry}\n")
        pl.SQLContext().execute(ATTACH_PROD)

    monkeypatch.delenv("POLARS_ICEBERG_REST_ALLOW_HTTP", raising=False)
    catalog = 'uri = "http://10.0.0.1"\ntoken = "t"'
    login = (
        'uri = "https://h"\nauthorization_type = "oauth2"\nclient_secret = "s"\n'
        'oauth2_server_uri = "http://10.0.0.1/t"'
    )
    for entry in [catalog, login]:
        with pytest.raises(SQLInterfaceError, match="allow_http = true in the entry"):
            attach(entry)
        attach(f"{entry}\nallow_http = true")
    monkeypatch.setenv("POLARS_ICEBERG_REST_ALLOW_HTTP", "1")
    attach(catalog)
    with pytest.raises(SQLInterfaceError, match="over plain http"):
        attach(f"{catalog}\nallow_http = false")


URI = 'uri = "https://h"'


@pytest.mark.parametrize(
    ("text", "name", "message"),
    [
        (None, "default", r"in POLARS_ICEBERG_REST_URI, or an entry \[default\] in"),
        ('[a]\nx = "s3cr3t', "a", r"is not valid TOML \(line 2, column \d+\): "),
        (
            'token = "s3cr3t"\n[a]',
            "a",
            r"key outside an entry, or an array of tables \(line 1, column 1\)",
        ),
        (f'token = {{ env = "X" }}\n[a]\n{URI}', "a", "key outside an entry"),
        (
            f"[a]\n{URI}",
            "s3cr3t",
            "no entry of the name in CATALOG; its entries are a",
        ),
        (f"[a.b]\n{URI}", "a.b", r"written in quotes, as \[\"a.b\"\]"),
        (f"[a.b]\n{URI}", "a", "has the table b "),
        (f"[a]\n{URI}\nregion = 1", "a", "has the key region .* which is not known"),
        (f'[a]\n{URI}\n"s3cr3t x" = 1', "a", "has a key .* which is not known"),
        (
            f'[a]\n{URI}\ncredential = "i:s3cr3t"',
            "a",
            "write client_id and client_secret",
        ),
        (f'[a]\n{URI}\nrest.signing-region = "x"', "a", "write sigv4_region"),
        (f'[a]\n{URI}\nscope = "x"', "a", "write oauth2_scope"),
        (f'[a]\n{URI}\n"s3.endpoint" = "x"', "a", "s3.endpoint .*no storage login"),
        (
            f'[a]\n{URI}\ntype = "delta"',
            "a",
            "type in the entry \\[a\\] .* only 'iceberg'",
        ),
        (f'[a]\n{URI}\nallow_http = "yes"', "a", "takes true or false"),
        (f'[a]\n{URI}\ntoken = {{ env = "" }}', "a", r"takes a string, or \{ env"),
        (
            f'[a]\n{URI}\ntoken = {{ env = "s3cr3t" }}',
            "a",
            r"token in the entry \[a\] .* reads a variable, which is not set",
        ),
        pytest.param(
            f'[a]\n{URI}\ntoken = {{ env = "EMPTY_X" }}',
            "a",
            "reads EMPTY_X, which is empty",
            marks=NO_EMPTY_VARIABLES,
        ),
        ('[a]\ntoken = "s3cr3t"', "a", "has no uri"),
        (
            '[a]\nuri = "https://s3cr3t@h"',
            "a",
            r"uri in the entry \[a\] .* no user info",
        ),
        (
            f'[a]\n{URI}\ntoken = "s3cr3t"\nauthorization_type = "sigv4"',
            "a",
            r"the entry \[a\] .* has the keys of two logins",
        ),
        (
            f'[a]\n{URI}\nauthorization_type = "sigv4"\nsigv4_service = "glue"',
            "a",
            r"needs SIGV4_REGION, .* or sigv4_region in the entry \[a\]",
        ),
        (
            f'[a]\n{URI}\nauthorization_type = "oauth2"\nclient_secret = ""\n'
            'oauth2_server_uri = "https://l/t"',
            "a",
            r"client_secret in the entry \[a\] .* is empty",
        ),
        (
            f'[a]\n{URI}\nclient_secret = "s3cr3t"',
            "a",
            "needs AUTHORIZATION_TYPE 'oauth2'",
        ),
    ],
)
def test_refused_catalogs_file(
    text: str | None,
    name: str,
    message: str,
    catalogs_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("POLARS_ICEBERG_REST_URI", raising=False)
    monkeypatch.delenv(SECRET, raising=False)
    monkeypatch.setenv("EMPTY_X", "")
    if text is not None:
        catalogs_file.write_text(text)
    with pytest.raises(SQLInterfaceError, match=message) as info:
        pl.SQLContext().execute(f"ATTACH '' AS c (TYPE iceberg, CATALOG '{name}')")
    assert SECRET not in str(info.value)


def test_catalogs_file_place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def attach() -> None:
        pl.SQLContext().execute(ATTACH_PROD)

    entry = f"[prod]\n{URI}\n"
    monkeypatch.delenv("POLARS_CATALOGS_FILE")
    home, config = tmp_path / "home", tmp_path / "config"
    for name in ["HOME", "USERPROFILE"]:
        monkeypatch.setenv(name, str(home))
    for name in ["XDG_CONFIG_HOME", "LOCALAPPDATA"]:
        monkeypatch.setenv(name, str(config))
    if sys.platform == "darwin":
        config = home / "Library/Application Support"
    path = config / "polars" / "catalogs.toml"
    path.parent.mkdir(parents=True)
    path.write_text(entry)
    attach()

    home.mkdir(exist_ok=True)
    (home / "other.toml").write_text(entry)
    monkeypatch.setenv("POLARS_CATALOGS_FILE", str(Path("~") / "other.toml"))
    attach()
    monkeypatch.setenv("POLARS_CATALOGS_FILE", "other.toml")
    with pytest.raises(SQLInterfaceError, match="must be an absolute path"):
        attach()


@NO_EMPTY_VARIABLES
def test_no_catalogs_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POLARS_CATALOGS_FILE", "")
    with pytest.raises(SQLInterfaceError, match="the empty POLARS_CATALOGS_FILE"):
        pl.SQLContext().execute(ATTACH_PROD)


@pytest.mark.skipif(sys.platform == "win32", reason="no file modes")
def test_catalogs_file_writable_by_all(catalogs_file: Path) -> None:
    catalogs_file.write_text(f"[prod]\n{URI}\n")
    catalogs_file.chmod(0o664)
    pl.SQLContext().execute(ATTACH_PROD)
    catalogs_file.chmod(0o666)
    with pytest.raises(
        SQLInterfaceError, match="every user of this machine can change"
    ):
        pl.SQLContext().execute(ATTACH_PROD)
