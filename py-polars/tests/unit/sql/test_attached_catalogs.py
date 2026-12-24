"""Iceberg REST catalogs attached with `ATTACH`, next to `register_catalog`."""

from __future__ import annotations

import json
import pickle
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

from tests.unit.io.iceberg_rest import (
    SECRET,
    attach_sql,
    error,
    rest_server,
)
from tests.unit.io.test_iceberg import (
    sqlcatalog_uses_null_pool_connections,  # noqa: F401
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from tests.unit.io.iceberg_rest import RestServer

pytestmark = [
    pytest.mark.write_disk,
    pytest.mark.usefixtures("sqlcatalog_uses_null_pool_connections"),
]

CONFIG = "config?warehouse=w"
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
    for name in ["AWS_ENDPOINT_URL", "AWS_ENDPOINT_URL_S3", "AWS_ENDPOINT"]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no_config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no_credentials"))
    with rest_server(tmp_path / "rest") as server:
        yield server


def test_names(server: RestServer) -> None:
    server.create(["ns", "t"], kv([1]))
    server.create(["ns", "sub", "t"], kv([2]))
    server.create(["n s", "x/%é"], kv([3]))
    ctx = attached(server)
    assert keys(ctx, "SELECT k FROM c.ns.t") == [1]
    assert keys(ctx, "SELECT k FROM c.ns.sub.t") == [2]
    assert keys(ctx, 'SELECT k FROM c."n s"."x/%é"') == [3]
    assert server.take_log() == [
        CONFIG,
        T,
        "namespaces/ns%1Fsub/tables/t",
        "namespaces/n%20s/tables/x%2F%25%C3%A9",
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
    with pytest.raises(SQLInterfaceError, match="relation 't' was not found"):
        ctx.execute("SELECT * FROM t", eager=True)
    with pytest.raises(ComputeError, match="cannot be part of the name of a schema"):
        ctx.execute('SELECT * FROM c."..".t', eager=True)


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
    # An empty override wins: no prefix.
    server.config = {"defaults": {"prefix": "unused"}, "overrides": {"prefix": ""}}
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
    ctx = attached(server)
    lf = ctx.execute("SELECT k FROM c.ns.t")
    assert lf.collect().item() == 1
    assert "c.ns.t" in lf.explain(optimized=False)
    assert SECRET not in lf.explain() + lf.explain(optimized=False) + repr(lf)
    with pytest.raises(ComputeError, match=r"'c\.ns\.t' cannot be serialized"):
        pickle.dumps(lf)
    gone = server.create(["ns", "gone"], kv([1]))
    location = gone.location().removeprefix("file://")
    for path in Path(location, "metadata").glob("*.avro"):
        path.unlink()
    with pytest.raises(OSError, match="offers its own storage credentials") as info:
        ctx.execute("SELECT k FROM c.ns.gone", eager=True)
    assert SECRET not in str(info.value)


def test_signed_metadata_location(
    server: RestServer, capfd: pytest.CaptureFixture[str]
) -> None:
    tbl = server.create(["ns", "t"], kv([1]))
    server.table = {"metadata-location": f"s3://b/m.json?sig={SECRET}#{SECRET}"}
    ctx = attached(server)
    assert keys(ctx, "SELECT k FROM c.ns.t") == [1]
    server.table["metadata"] = {"format-version": 99}
    with pytest.raises(PolarsError, match=r"s3://b/m\.json") as info:
        ctx.execute("SELECT * FROM c.ns.t", eager=True)
    assert SECRET not in str(info.value)
    # An older metadata file is read with its signature.
    tbl.append(kv([2]))
    metadata = json.loads(tbl.metadata.model_dump_json())
    entry = metadata["metadata-log"][-1]
    url = f"{server.origin}/old.json"
    entry["metadata-file"] = f"{url}?sig={SECRET}"
    metadata["snapshots"][0]["manifest-list"] = f"https://h/m.avro?sig={SECRET}"
    # Without the parent, the snapshot log may have a gap.
    metadata["snapshots"][-1]["parent-snapshot-id"] = None
    server.table = {"metadata": metadata}
    server.on_request = lambda uri: (
        error(404, "Gone") if uri.startswith("/old.json") else None
    )
    then = datetime.fromtimestamp(entry["timestamp-ms"] / 1000, tz=UTC).isoformat()
    server.take_log()
    capfd.readouterr()
    with (
        pl.Config(verbose=True),
        pytest.raises(
            PolarsError, match=r"/old\.json could not be read \(entity"
        ) as info,
    ):
        ctx.execute(f"SELECT * FROM c.ns.t FOR TIMESTAMP AS OF '{then}'", eager=True)
    assert f"/old.json?sig={SECRET}" in server.take_log()
    log = capfd.readouterr().err.splitlines()
    assert any(line.endswith("older metadata file: " + url) for line in log)
    assert SECRET not in str(info.value)
    out = ctx.execute('SELECT file FROM c.ns."t$metadata_log_entries"', eager=True)
    assert url in out["file"].to_list()
    out = ctx.execute('SELECT manifest_list FROM c.ns."t$snapshots"', eager=True)
    assert out["manifest_list"][0] == "https://h/m.avro"


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (error(401, "NotAuthorizedException"), "requires a login"),
        (error(403, "ForbiddenException"), "denies access to this table"),
        (error(400, f"a/{SECRET}"), r"refuses the request \(status 400 of"),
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
        ("(TYPE iceberg, CATALOG 'default')", "CATALOG is not supported yet"),
        ("(TYPE iceberg, CATALOG_TYPE 'rest')", "is not needed"),
        (
            "(TYPE iceberg, URI 'http://h', TOKEN 's3cr3t')",
            "TOKEN is not supported yet",
        ),
        ("(TYPE iceberg, CLIENT_SECRET 's3cr3t')", "takes no secrets"),
        ("(TYPE iceberg, REGION 's3cr3t')", "unknown ATTACH option 'REGION'"),
        ("(TYPE iceberg, URI = 's3cr3t')", "invalid ATTACH statement"),
    ],
)
def test_refused_options(options: str, message: str) -> None:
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
    with pytest.raises(SQLInterfaceError, match="no metadata table such as 't\\$nope'"):
        ctx.execute('SELECT * FROM c.ns."t$nope"')
    with pytest.raises(SQLInterfaceError, match="cannot be read as of a version"):
        ctx.execute('SELECT * FROM c.ns."t$refs" FOR VERSION AS OF 1')
    assert server.log == []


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
