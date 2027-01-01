"""A local Iceberg REST catalog for tests, over the tables of a `SqlCatalog`."""

from __future__ import annotations

import json
import re
import threading
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, parse_qsl, unquote

from pyiceberg.catalog.sql import SqlCatalog
from pyiceberg.exceptions import NoSuchNamespaceError, NoSuchTableError
from werkzeug.serving import make_server

from tests.unit.io.test_iceberg import format_file_uri_iceberg

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    import pyarrow as pa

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
            body = environ["wsgi.input"].read(int(environ["CONTENT_LENGTH"]))
            self.forms.append(dict(parse_qsl(body.decode(), strict_parsing=True)))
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
        found = re.search("/namespaces/([^/]+)/tables/([^/]+)$", path)
        assert found is not None, uri
        parts = [*found[1].split(separator), found[2]]
        try:
            tbl = self.catalog.load_table(tuple(unquote(part) for part in parts))
        except NoSuchTableError:
            return error(404, "NoSuchTableException")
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
