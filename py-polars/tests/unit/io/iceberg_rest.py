"""A local Iceberg REST catalog for tests, over the tables of a `SqlCatalog`."""

from __future__ import annotations

import json
import re
import threading
import uuid
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, parse_qsl, unquote

import pyarrow as pa
from pyiceberg.catalog.sql import SqlCatalog
from pyiceberg.exceptions import NoSuchNamespaceError, NoSuchTableError
from werkzeug.serving import make_server

from tests.unit.io.test_iceberg import format_file_uri_iceberg

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    import pytest

    from tests.unit.io.cloud.conftest import CountingS3

# In each answer that may not be shown.
SECRET = "s3cr3t"


class RestServer:
    """
    Answers the config, table and listing calls of a REST catalog.

    `log` has the raw request URIs in order. The answers name a metadata file that does
    not exist: the metadata comes with the answer. Listings have pages of `page_size`
    entries if it is set.
    """

    def __init__(
        self,
        tmp_path: Path,
        warehouse: str | None = None,
        properties: dict[str, str] | None = None,
    ) -> None:
        tmp_path.mkdir()
        self.warehouse = warehouse or format_file_uri_iceberg(tmp_path)
        self.catalog = SqlCatalog(
            "rest",
            uri=f"sqlite:///{tmp_path / 'catalog.db'}",
            warehouse=self.warehouse,
            **(properties or {}),
        )
        self.n_tables = 0
        self.config: dict[str, Any] = {"defaults": {}, "overrides": {}}
        # Added to the answers on a table.
        self.table: dict[str, Any] = {}
        self.log: list[str] = []
        # The `Authorization` header of each request in `log`.
        self.logins: list[str | None] = []
        self.headers: list[dict[str, str]] = []
        # The form of each `POST`.
        self.forms: list[dict[str, str]] = []
        self.page_size: int | None = None
        # The body of each request to plan a scan.
        self.plans: list[dict[str, Any]] = []
        # Gives a status, headers and a body for a request URI, or `None`.
        self.on_request: (
            Callable[[str], tuple[int, dict[str, str], str] | None] | None
        ) = None
        self.server = make_server("127.0.0.1", 0, self._app, threaded=True)
        self.origin = f"http://127.0.0.1:{self.server.server_port}"
        self.uri = f"{self.origin}/catalog"

    def create(self, parts: list[str], data: pa.Table) -> Any:
        namespace = tuple(parts[:-1])
        for i in range(len(namespace)):
            self.catalog.create_namespace_if_not_exists(namespace[: i + 1])
        self.n_tables += 1
        tbl = self.catalog.create_table(
            (*namespace, parts[-1]),
            data.schema,
            location=f"{self.warehouse}/t{self.n_tables}",
        )
        tbl.append(data)
        return tbl

    def take_log(self) -> list[str]:
        log, self.log = self.log, []
        return [uri.removeprefix("/catalog/v1/") for uri in log]

    def _app(self, environ: dict[str, Any], start_response: Any) -> Any:
        # `PATH_INFO` is decoded.
        uri = environ["REQUEST_URI"]
        self.log.append(uri)
        self.logins.append(environ.get("HTTP_AUTHORIZATION"))
        self.headers.append(
            {
                key.removeprefix("HTTP_").replace("_", "-").lower(): value
                for key, value in environ.items()
                if key.startswith("HTTP_")
            }
        )
        if environ["REQUEST_METHOD"] == "POST":
            body = environ["wsgi.input"].read(int(environ["CONTENT_LENGTH"])).decode()
            if uri.endswith("/plan"):
                self.plans.append(json.loads(body))
            else:
                self.forms.append(dict(parse_qsl(body, strict_parsing=True)))
        answer = self.on_request(uri) if self.on_request is not None else None
        status, headers, body = answer or self._answer(uri)
        start_response(
            f"{status} X", [("Content-Type", "application/json"), *headers.items()]
        )
        return [body.encode()]

    def _answer(self, uri: str) -> tuple[int, dict[str, str], str]:
        path, _, query = uri.partition("?")
        if path == "/catalog/v1/config":
            return 200, {}, json.dumps(self.config)
        defaults = self.config.get("defaults", {})
        separator = defaults.get("namespace-separator", "%1F")
        args = parse_qs(query)
        if path == "/catalog/v1/namespaces":
            parent = args.get("parent", [""])[0]
            parent_parts = tuple(parent.split(unquote(separator))) if parent else ()
            try:
                namespaces = self.catalog.list_namespaces(parent_parts)
            except NoSuchNamespaceError:
                return error(404, "NoSuchNamespaceException")
            return self._page("namespaces", [list(n) for n in sorted(namespaces)], args)
        found = re.search("/namespaces/([^/]+)/tables$", path)
        if found is not None:
            namespace = tuple(unquote(p) for p in found[1].split(separator))
            try:
                tables = self.catalog.list_tables(namespace)
            except NoSuchNamespaceError:
                return error(404, "NoSuchNamespaceException")
            identifiers = [
                {"namespace": list(t[:-1]), "name": t[-1]} for t in sorted(tables)
            ]
            return self._page("identifiers", identifiers, args)
        found = re.search("/namespaces/([^/]+)/tables/([^/]+)(/plan)?$", path)
        assert found is not None, uri
        parts = [*found[1].split(separator), found[2]]
        try:
            tbl = self.catalog.load_table(tuple(unquote(part) for part in parts))
        except NoSuchTableError:
            return error(404, "NoSuchTableException")
        if found[3]:
            return 200, {}, json.dumps(plan(tbl, self.plans[-1].get("snapshot-id")))
        metadata = tbl.io.new_input(tbl.metadata_location).open().read()
        answer = {
            "metadata-location": f"{tbl.location()}/metadata/gone.metadata.json",
            "metadata": json.loads(metadata),
            **self.table,
        }
        return 200, {}, json.dumps(answer)

    def _page(
        self, key: str, items: list[Any], args: dict[str, list[str]]
    ) -> tuple[int, dict[str, str], str]:
        start = int(args.get("pageToken", ["0"])[0])
        end = len(items) if self.page_size is None else start + self.page_size
        token = str(end) if end < len(items) else None
        return 200, {}, json.dumps({key: items[start:end], "next-page-token": token})


def plan(tbl: Any, snapshot_id: int | None) -> dict[str, Any]:
    """The files of a snapshot, or of the newest one."""
    files = [task.file for task in tbl.scan(snapshot_id=snapshot_id).plan_files()]
    tasks = [
        {
            "data-file": {
                "spec-id": file.spec_id,
                "content": "data",
                "file-path": file.file_path,
                "file-format": "parquet",
                "file-size-in-bytes": file.file_size_in_bytes,
                "record-count": file.record_count,
            }
        }
        for file in files
    ]
    return {"status": "completed", "plan-id": "p", "file-scan-tasks": tasks}


def error(status: int, kind: str) -> tuple[int, dict[str, str], str]:
    body = {"message": f"see https://h/?sig={SECRET}", "type": kind, "code": status}
    return status, {}, json.dumps({"error": body})


@contextmanager
def rest_server(
    tmp_path: Path,
    warehouse: str | None = None,
    properties: dict[str, str] | None = None,
) -> Iterator[RestServer]:
    """A server whose tables are in `warehouse`, local by default."""
    server = RestServer(tmp_path, warehouse, properties)
    thread = threading.Thread(target=server.server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.server.shutdown()
        thread.join()
        server.server.server_close()


def attach_sql(
    uri: str,
    name: str = "c",
    warehouse: str = "w",
    how: str = "",
    token: str | None = None,
) -> str:
    login = "" if token is None else f", TOKEN '{token}'"
    return f"ATTACH {how} '{warehouse}' AS {name} (TYPE iceberg, URI '{uri}'{login})"


def kv(keys: list[int]) -> pa.Table:
    return pa.table({"k": pa.array(keys, pa.int64())})


@contextmanager
def only_rest_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[RestServer]:
    """A server, without logins, endpoints and settings of this machine."""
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
