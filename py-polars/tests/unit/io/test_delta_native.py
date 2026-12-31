from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from shutil import copytree
from threading import Barrier, BrokenBarrierError, Thread
from typing import TYPE_CHECKING
from unittest.mock import patch
from uuid import uuid4

import pyarrow as pa
import pytest
from deltalake import DeltaTable, write_deltalake

import polars as pl
import polars._plr as plr
from polars.exceptions import ComputeError
from polars.io.cloud._utils import NoPickleOption
from polars.io.cloud.credential_provider._builder import (
    _init_credential_provider_builder,
)
from polars.io.delta._dataset import DeltaDataset
from polars.testing import assert_frame_equal
from tests.unit.io.test_delta_deletion_vector import (
    create_dv_table_multi,
    serialize_dv,
)

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any, Literal

    from polars.io.cloud.credential_provider._providers import (
        CredentialProviderFunction,
    )
    from tests.conftest import PlMonkeyPatch

pytestmark = [
    pytest.mark.write_disk,
    pytest.mark.skipif(sys.platform == "win32", reason="requires native local paths"),
    pytest.mark.skipif(
        not hasattr(plr, "_delta_plugin_plan"), reason="requires the Delta plugin host"
    ),
]


@pytest.fixture
def table(tmp_path: Path) -> Path:
    path = tmp_path / "table"
    write_deltalake(path, pa.table({"a": [1, 2]}))
    return path


@pytest.fixture
def installed_plugin(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("polars_delta", exc_type=ModuleNotFoundError)
    monkeypatch.delenv("POLARS_DELTA_PLANNER", raising=False)


def test_delta_native_missing_wheel(table: Path) -> None:
    # The plugin registry keeps a successfully loaded capsule for the process.
    script = """
import os
import sys
import warnings

import polars as pl

sys.modules["polars_delta"] = None
os.environ.pop("POLARS_DELTA_PLANNER", None)
with warnings.catch_warnings():
    warnings.simplefilter("error", pl.exceptions.PerformanceWarning)
    assert pl.scan_delta(sys.argv[1]).collect()["a"].to_list() == [1, 2]

os.environ["POLARS_DELTA_PLANNER"] = "native"
try:
    pl.scan_delta(sys.argv[1]).collect_schema()
except ImportError as exc:
    assert "polars_delta" in str(exc) or "polars-delta" in str(exc)
else:
    raise AssertionError("strict native mode accepted a missing wheel")
"""
    subprocess.run([sys.executable, "-c", script, str(table)], check=True, timeout=30)


@pytest.mark.parametrize("route", [None, "native", "deltalake"])
def test_delta_native_unsupported_fallback(
    table: Path, monkeypatch: pytest.MonkeyPatch, route: str | None
) -> None:
    if route is None:
        monkeypatch.delenv("POLARS_DELTA_PLANNER", raising=False)
    else:
        monkeypatch.setenv("POLARS_DELTA_PLANNER", route)

    init = DeltaTable.__init__
    with (
        patch.object(
            plr,
            "_delta_plugin_plan",
            side_effect=plr._DeltaUnsupportedError("unsupported test feature"),
        ) as native,
        patch.object(DeltaTable, "__init__", autospec=True, side_effect=init) as legacy,
    ):
        lf = pl.scan_delta(table)
        if route == "native":
            with pytest.raises(NotImplementedError, match="unsupported test feature"):
                lf.collect_schema()
        else:
            assert lf.collect_schema() == pl.Schema({"a": pl.Int64})
            assert_frame_equal(lf.collect(), pl.DataFrame({"a": [1, 2]}))
        assert native.call_count == int(route != "deltalake")
        assert legacy.call_count == int(route != "native")


@pytest.mark.parametrize("verbose", [False, True])
def test_delta_native_plugin_fallback_diagnostic(
    table: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    verbose: bool,
) -> None:
    monkeypatch.delenv("POLARS_DELTA_PLANNER", raising=False)
    monkeypatch.setenv("POLARS_VERBOSE", "1" if verbose else "0")
    diagnostic = "test-only plugin loader details"
    with patch.object(
        plr,
        "_delta_plugin_plan",
        side_effect=plr._DeltaPluginUnavailableError(diagnostic),
    ):
        assert pl.scan_delta(table).collect_schema() == pl.Schema({"a": pl.Int64})

    stderr = capsys.readouterr().err
    assert (
        "DeltaDataset: using deltalake: native Delta planner plugin unavailable"
        in stderr
    ) == verbose
    assert diagnostic not in stderr


def test_delta_native_preserves_aws_profile_without_boto3(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("POLARS_DELTA_PLANNER", "native")
    monkeypatch.setenv("POLARS_DISABLE_PYTHON_CREDENTIAL_CACHING", "1")
    monkeypatch.setitem(sys.modules, "boto3", None)

    scan = pl.scan_delta(
        "s3://example/table", storage_options={"aws_profile": "requested-profile"}
    )
    with (
        patch.object(
            plr,
            "_delta_plugin_plan",
            side_effect=plr._DeltaPluginUnavailableError("test planner"),
        ) as plan,
        pytest.raises(ImportError, match="test planner"),
    ):
        scan.collect_schema()

    builder = plan.call_args.kwargs["credential_provider"]
    assert builder is not None
    assert json.loads(builder._auto_init_config_json())["aws"]["profile_name"] == (
        "requested-profile"
    )


def test_delta_native_rejects_supplied_table(
    table: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("POLARS_DELTA_PLANNER", raising=False)
    opened = pl.scan_delta(DeltaTable(table))
    assert opened.collect_schema() == pl.Schema({"a": pl.Int64})

    monkeypatch.setenv("POLARS_DELTA_PLANNER", "native")
    assert_frame_equal(opened.collect(), pl.DataFrame({"a": [1, 2]}))
    with pytest.raises(NotImplementedError, match=r"(?i)native planner"):
        pl.scan_delta(DeltaTable(table)).collect_schema()


@pytest.mark.usefixtures("installed_plugin")
@pytest.mark.parametrize("route", [None, "native"])
def test_delta_native_invalid_version(
    table: Path, monkeypatch: pytest.MonkeyPatch, route: str | None
) -> None:
    if route is not None:
        monkeypatch.setenv("POLARS_DELTA_PLANNER", route)
    with (
        patch.object(DeltaTable, "__init__", side_effect=AssertionError("legacy open")),
        pytest.raises(ValueError, match="99"),
    ):
        pl.scan_delta(table, version=99).collect_schema()


@pytest.mark.usefixtures("installed_plugin")
@pytest.mark.parametrize("min_reader_version", [None, 0], ids=["missing", "invalid"])
def test_delta_native_malformed_protocol(
    table: Path, min_reader_version: int | None
) -> None:
    log = table / "_delta_log" / f"{0:020d}.json"
    actions = [json.loads(line) for line in log.read_text().splitlines()]
    if min_reader_version is None:
        actions = [action for action in actions if "protocol" not in action]
    else:
        protocol = next(
            action["protocol"] for action in actions if "protocol" in action
        )
        protocol["minReaderVersion"] = min_reader_version
    log.write_text("".join(json.dumps(action) + "\n" for action in actions))
    with (
        patch.object(DeltaTable, "__init__", side_effect=AssertionError("legacy open")),
        pytest.raises(ComputeError, match=r"(?i)protocol"),
    ):
        pl.scan_delta(table).collect_schema()


@pytest.mark.usefixtures("installed_plugin")
def test_delta_native_partition_and_statistics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "partitioned"
    for partition, bounds in [(1, [1, 2]), (2, [10, 11])]:
        write_deltalake(
            path,
            pa.table({"a": bounds, "p": [partition, partition]}),
            partition_by=["p"],
            mode="append",
        )

    monkeypatch.setenv("POLARS_DELTA_PLANNER", "deltalake")
    expected = pl.scan_delta(path)
    expected_schema = expected.collect_schema()
    predicate = (pl.col.p == 2) & (pl.col.a > 10)
    expected_rows = expected.filter(predicate).collect()
    assert_frame_equal(expected_rows, pl.DataFrame({"a": [11], "p": [2]}))

    monkeypatch.setenv("POLARS_DELTA_PLANNER", "native")
    with patch.object(
        DeltaTable, "__init__", side_effect=AssertionError("legacy open")
    ):
        native = pl.scan_delta(path)
        assert native.collect_schema() == expected_schema
        assert_frame_equal(native.filter(predicate).collect(), expected_rows)


@pytest.mark.usefixtures("installed_plugin")
def test_delta_native_prunes_before_reading_deletion_vectors(tmp_path: Path) -> None:
    path = tmp_path / "dv"
    create_dv_table_multi(
        path,
        [(pa.table({"a": [1, 2]}), []), (pa.table({"a": [10, 11, 12]}), [2])],
    )
    with patch.object(
        DeltaTable, "__init__", side_effect=AssertionError("legacy open")
    ):
        scan = pl.scan_delta(path)
        assert_frame_equal(
            scan.select(pl.col.a.max()).collect(), pl.DataFrame({"a": [11]})
        )
        [dv] = path.glob("deletion_vector*")
        dv.unlink()

        # The pinned scan reuses the mask. A fresh plan still needs the object.
        assert_frame_equal(
            scan.select(pl.col.a.max()).collect(), pl.DataFrame({"a": [11]})
        )

        # Open after removal so schema and explain also exercise a fresh plan.
        scan = pl.scan_delta(path)
        assert scan.collect_schema() == pl.Schema({"a": pl.Int64})
        scan.explain()
        assert_frame_equal(
            scan.filter(pl.col.a < 5).collect(), pl.DataFrame({"a": [1, 2]})
        )
        assert scan.filter(pl.col.a < 0).collect().is_empty()
        with pytest.raises(
            (ComputeError, FileNotFoundError),
            match=r"(?i)deletion|not found|no such file",
        ):
            scan.collect()


@pytest.mark.usefixtures("installed_plugin")
def test_delta_native_concurrent_first_open(
    table: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("POLARS_DISABLE_PYTHON_CREDENTIAL_CACHING", "1")
    start = Barrier(2, timeout=10)
    credential_calls = 0

    def provider() -> tuple[dict[str, str], None]:
        nonlocal credential_calls
        credential_calls += 1
        return {}, None

    scan = pl.scan_delta(table, credential_provider=provider)

    def schema() -> pl.Schema:
        start.wait()
        return scan.collect_schema()

    with (
        patch.object(plr, "_delta_plugin_plan", wraps=plr._delta_plugin_plan) as plan,
        patch.object(DeltaTable, "__init__", side_effect=AssertionError("legacy open")),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        results = [pool.submit(schema) for _ in range(2)]
        assert [result.result() for result in results] == [
            pl.Schema({"a": pl.Int64})
        ] * 2
    assert plan.call_count == credential_calls == 1


@pytest.mark.usefixtures("installed_plugin")
def test_delta_native_provider_error_is_final(
    table: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("POLARS_DISABLE_PYTHON_CREDENTIAL_CACHING", "1")
    calls = 0

    def provider() -> tuple[dict[str, str], None]:
        nonlocal calls
        calls += 1
        msg = "credential provider failed"
        raise ImportError(msg)

    with (
        patch.object(DeltaTable, "__init__", side_effect=AssertionError("legacy open")),
        pytest.raises(ImportError, match="credential provider failed"),
    ):
        pl.scan_delta(table, credential_provider=provider).collect_schema()
    assert calls == 1


@pytest.mark.usefixtures("installed_plugin")
@pytest.mark.parametrize("planning_expiry", [0, None], ids=["renewed", "static"])
def test_delta_native_cloud_deletion_vector_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, planning_expiry: int | None
) -> None:
    pytest.importorskip("boto3")
    pytest.importorskip("moto")
    from tests.unit.io.cloud.conftest import CountingS3

    monkeypatch.setenv("POLARS_DELTA_PLANNER", "native")
    monkeypatch.setenv("POLARS_DISABLE_PYTHON_CREDENTIAL_CACHING", "1")

    local = tmp_path / "local"
    create_dv_table_multi(local, [(pa.table({"a": [1, 2, 3]}), [1])])
    s3 = CountingS3()
    log_signers: list[str] = []
    dv_signers: list[str] = []

    def record_request(environ: dict[str, Any]) -> None:
        path = environ["PATH_INFO"]
        auth = environ.get("HTTP_AUTHORIZATION", "")
        signer = auth.partition("Credential=")[2].partition("/")[0]
        if "_delta_log" in path or "_delta_log" in environ["QUERY_STRING"]:
            log_signers.append(signer)
        elif path.endswith(".bin"):
            dv_signers.append(signer)

    calls = 0

    def provider() -> tuple[dict[str, str], int | None]:
        nonlocal calls
        calls += 1
        # The first expiry is already past, so resolution retries immediately.
        # The host accepts expiry 0 for the current request and refreshes on the next.
        key, expiry = {
            1: ("expired-key", 1),
            2: ("planning-key", planning_expiry),
            3: ("renewed-key", None),
        }[calls]
        return {
            "aws_access_key_id": key,
            "aws_secret_access_key": "test-secret",
        }, expiry

    server = Thread(target=s3.server.serve_forever, daemon=True)
    server.start()
    try:
        bucket = f"delta-credentials-{uuid4().hex}"
        s3.client.create_bucket(Bucket=bucket)
        for path in local.rglob("*"):
            if path.is_file():
                s3.client.put_object(
                    Bucket=bucket,
                    Key=f"t/{path.relative_to(local).as_posix()}",
                    Body=path.read_bytes(),
                )
        s3.on_request = record_request
        scan = pl.scan_delta(
            f"s3://{bucket}/t",
            storage_options={
                "aws_endpoint_url": s3.endpoint,
                "aws_region": "us-east-1",
                "aws_allow_http": "true",
            },
            credential_provider=provider,
        )
        assert scan.collect_schema() == pl.Schema({"a": pl.Int64})
        assert calls == 2
        assert set(log_signers) == {"planning-key"}
        assert dv_signers == []
        log_reads = len(log_signers)

        assert_frame_equal(scan.collect(), pl.DataFrame({"a": [1, 3]}))
        assert len(log_signers) == log_reads
        assert calls == (2 if planning_expiry is None else 3)
        assert set(dv_signers) == {
            "planning-key" if planning_expiry is None else "renewed-key"
        }
    finally:
        s3.server.shutdown()
        s3.server.server_close()
        server.join()


def _expanded_delta_scan(
    uri: str,
    *,
    storage_options: dict[str, str] | None = None,
    credential_provider: CredentialProviderFunction | Literal["auto"] | None = None,
    filter_columns: list[str] | None = None,
) -> pl.LazyFrame:
    dataset = DeltaDataset(
        table_=NoPickleOption(None),
        table_uri_=uri,
        version=None,
        storage_options=storage_options,
        credential_provider_builder=_init_credential_provider_builder(
            credential_provider, uri, storage_options, "scan_delta"
        ),
        delta_table_options=None,
        use_pyarrow=False,
        pyarrow_options=None,
    )
    expanded = dataset.to_dataset_scan(filter_columns=filter_columns)
    assert expanded is not None
    return expanded[0]


@pytest.mark.usefixtures("installed_plugin")
def test_delta_native_expanded_scan_serialization_prunes_missing_vector(
    tmp_path: Path,
) -> None:
    path = tmp_path / "dv"
    create_dv_table_multi(
        path,
        [(pa.table({"a": [1, 2]}), []), (pa.table({"a": [10, 11, 12]}), [2])],
    )
    scan = _expanded_delta_scan(str(path), filter_columns=["a"])
    serialized = scan.serialize()

    restored = pl.LazyFrame.deserialize(io.BytesIO(serialized))
    assert_frame_equal(
        restored.collect().sort("a"), pl.DataFrame({"a": [1, 2, 10, 11]})
    )

    [vector] = path.glob("deletion_vector*")
    vector.unlink()
    restored = pl.LazyFrame.deserialize(io.BytesIO(serialized))
    assert_frame_equal(
        restored.filter(pl.col.a < 5).collect(), pl.DataFrame({"a": [1, 2]})
    )
    with pytest.raises(
        (ComputeError, FileNotFoundError), match=r"(?i)deletion|not found|no such file"
    ):
        restored.collect()


@pytest.mark.usefixtures("installed_plugin")
@pytest.mark.parametrize(
    "provider_kind", ["auto-to-native", "native-to-auto", "custom"]
)
def test_delta_native_expanded_scan_serialization_cloud_credentials(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, provider_kind: str
) -> None:
    pytest.importorskip("boto3")
    pytest.importorskip("moto")
    from tests.unit.io.cloud.conftest import CountingS3

    for name in list(os.environ):
        if name.startswith("AWS_"):
            plmonkeypatch.delenv(name)
    plmonkeypatch.setenv("POLARS_DELTA_PLANNER", "native")
    plmonkeypatch.setenv("POLARS_DISABLE_PYTHON_CREDENTIAL_CACHING", "1")
    # Simulate transfer between processes with independent store and provider caches.
    plmonkeypatch.setenv("POLARS_CREDENTIAL_PROVIDER_BUILDER_CACHE_SIZE", "0")
    plmonkeypatch.setenv("POLARS_OBJECT_STORE_CACHE_SIZE", "0")

    local = tmp_path / "local"
    create_dv_table_multi(local, [(pa.table({"a": [1, 2, 3]}), [1])])
    s3 = CountingS3()
    config = tmp_path / "config"
    credentials = tmp_path / "credentials"
    plmonkeypatch.setenv("AWS_CONFIG_FILE", str(config))
    plmonkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(credentials))

    def configure(endpoint: str, key: str) -> None:
        config.write_text(
            f"[profile selected]\nregion = us-east-1\nendpoint_url = {endpoint}\n"
        )
        credentials.write_text(
            f"[selected]\naws_access_key_id = {key}\n"
            "aws_secret_access_key = test-secret\n"
        )

    configure(s3.endpoint, "client-planning-key")
    signers: dict[str, set[str]] = {"log": set(), "parquet": set(), "vector": set()}

    def record_request(environ: dict[str, Any]) -> None:
        path = environ["PATH_INFO"]
        query = environ["QUERY_STRING"]
        auth = environ.get("HTTP_AUTHORIZATION", "")
        key = auth.partition("Credential=")[2].partition("/")[0]
        if "_delta_log" in path or "_delta_log" in query:
            signers["log"].add(key)
        elif path.endswith(".parquet"):
            signers["parquet"].add(key)
        elif path.endswith(".bin"):
            signers["vector"].add(key)

    server = Thread(target=s3.server.serve_forever, daemon=True)
    server.start()
    try:
        bucket = f"delta-profile-{uuid4().hex}"
        s3.client.create_bucket(Bucket=bucket)
        for path in local.rglob("*"):
            if path.is_file():
                s3.client.put_object(
                    Bucket=bucket,
                    Key=f"t/{path.relative_to(local).as_posix()}",
                    Body=path.read_bytes(),
                )
        s3.on_request = record_request
        uri = f"s3://{bucket}/t"
        options = {"aws_profile": "selected", "allow_http": "true"}
        provider: CredentialProviderFunction | Literal["auto"] = "auto"
        if provider_kind == "custom":
            options = {
                "endpoint_url": s3.endpoint,
                "region": "us-east-1",
                "allow_http": "true",
            }

            def custom_provider() -> tuple[dict[str, str], None]:
                return {
                    "aws_access_key_id": os.environ["POLARS_TEST_PROVIDER_KEY"],
                    "aws_secret_access_key": "test-secret",
                }, None

            provider = custom_provider
            plmonkeypatch.setenv("POLARS_TEST_PROVIDER_KEY", "client-planning-key")

        with plmonkeypatch.context() as sender:
            if provider_kind == "native-to-auto":
                sender.setitem(sys.modules, "boto3", None)
            scan = _expanded_delta_scan(
                uri, storage_options=options, credential_provider=provider
            )
            serialized = scan.serialize()
        if provider_kind != "custom":
            assert b"AutoInit" in serialized
            assert b"test-secret" not in serialized
        assert b"client-planning-key" not in serialized
        assert signers == {
            "log": {"client-planning-key"},
            "parquet": set(),
            "vector": set(),
        }

        if provider_kind == "auto-to-native":
            # The planned endpoint overrides the worker profile endpoint.
            configure("http://127.0.0.1:1", "worker-profile-key")
            plmonkeypatch.setitem(sys.modules, "boto3", None)
        elif provider_kind == "native-to-auto":
            # With no endpoint in the plan, apply the worker's Python profile settings.
            configure(s3.endpoint, "worker-profile-key")
        else:
            plmonkeypatch.setenv("POLARS_TEST_PROVIDER_KEY", "worker-profile-key")
        signers["log"].clear()
        restored = pl.LazyFrame.deserialize(io.BytesIO(serialized))
        assert_frame_equal(restored.collect(), pl.DataFrame({"a": [1, 3]}))
        assert signers == {kind: {"worker-profile-key"} for kind in signers}
    finally:
        s3.server.shutdown()
        s3.server.server_close()
        server.join()


@pytest.mark.usefixtures("installed_plugin")
def test_delta_native_cloud_deletion_vector_overlap_and_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("boto3")
    pytest.importorskip("moto")
    from tests.unit.io.cloud.conftest import CountingS3

    monkeypatch.setenv("POLARS_DELTA_PLANNER", "native")
    monkeypatch.setenv("POLARS_INFLIGHT_REQUEST_BUDGET", "2")

    local = tmp_path / "local"
    create_dv_table_multi(
        local, [(pa.table({"a": [1, 2]}), [0]), (pa.table({"a": [3, 4]}), [1])]
    )
    s3 = CountingS3()
    bucket = f"delta-overlap-{uuid4().hex}"
    dv_keys = {f"{bucket}/t/{path.name}" for path in local.glob("*.bin")}
    assert len(dv_keys) == 2
    overlap = Barrier(2, timeout=5)

    def wait_for_both_reads(environ: dict[str, Any]) -> bytes | None:
        if (
            environ["REQUEST_METHOD"] == "GET"
            and environ["PATH_INFO"].lstrip("/") in dv_keys
        ):
            try:
                overlap.wait()
            except BrokenBarrierError:
                return b"Distinct deletion vector GETs did not overlap"
        return None

    server = Thread(target=s3.server.serve_forever, daemon=True)
    server.start()
    try:
        s3.client.create_bucket(Bucket=bucket)
        for path in local.rglob("*"):
            if path.is_file():
                s3.client.put_object(
                    Bucket=bucket,
                    Key=f"t/{path.relative_to(local).as_posix()}",
                    Body=path.read_bytes(),
                )

        s3.on_request = wait_for_both_reads
        mark = len(s3.log)
        scan = pl.scan_delta(
            f"s3://{bucket}/t",
            storage_options=s3.storage_options,
            credential_provider=None,
        ).sort("a")
        expected = pl.DataFrame({"a": [2, 3]})
        assert_frame_equal(scan.collect(), expected)
        dv_gets = [
            key
            for method, key, _ in s3.since(mark)
            if method == "GET" and key in dv_keys
        ]
        assert sorted(dv_gets) == sorted(dv_keys)

        s3.on_request = None
        mark = len(s3.log)
        assert_frame_equal(scan.collect(), expected)
        assert not any(key in dv_keys for _, key, _ in s3.since(mark))
    finally:
        s3.server.shutdown()
        s3.server.server_close()
        server.join()


@pytest.mark.usefixtures("installed_plugin")
def test_delta_native_serialization_pins_only_opened_scans(
    table: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(table.parent)
    opened = pl.scan_delta(table.name)
    assert opened.collect_schema() == pl.Schema({"a": pl.Int64})
    pinned = opened.serialize()
    unresolved = pl.scan_delta(table).serialize()

    write_deltalake(table, pa.table({"a": [3]}), mode="append")
    replacement = table.parent / "replacement"
    write_deltalake(replacement, pa.table({"a": [4]}))
    elsewhere = table.parent / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    def restore(data: bytes) -> pl.LazyFrame:
        return pl.LazyFrame.deserialize(io.BytesIO(data))

    with patch.object(
        DeltaTable, "__init__", side_effect=AssertionError("legacy open")
    ):
        assert_frame_equal(restore(pinned).collect(), pl.DataFrame({"a": [1, 2]}))
        assert_frame_equal(
            restore(unresolved).collect().sort("a"), pl.DataFrame({"a": [1, 2, 3]})
        )

        # A replacement at the same canonical location has the same schema and version.
        table.rename(table.with_name("original"))
        replacement.rename(table)
        with pytest.raises(
            ComputeError, match=r"(?i)identity|table.id|changed|replaced"
        ):
            restore(pinned).collect()


@pytest.mark.usefixtures("installed_plugin")
def test_delta_native_serialization_rejects_missing_pinned_version(table: Path) -> None:
    write_deltalake(table, pa.table({"a": [3]}), mode="append")
    opened = pl.scan_delta(table)
    assert opened.collect_schema() == pl.Schema({"a": pl.Int64})
    pinned = opened.serialize()

    replacement = table.with_name("replacement")
    write_deltalake(replacement, pa.table({"a": [4]}))
    table.rename(table.with_name("original"))
    replacement.rename(table)

    with (
        patch.object(DeltaTable, "__init__", side_effect=AssertionError("legacy open")),
        pytest.raises(ComputeError, match="pinned Delta version 1 is unavailable"),
    ):
        pl.LazyFrame.deserialize(io.BytesIO(pinned)).collect()


@pytest.mark.usefixtures("installed_plugin")
def test_delta_native_serialization_rejects_expired_pinned_version(table: Path) -> None:
    opened = pl.scan_delta(table)
    assert opened.collect_schema() == pl.Schema({"a": pl.Int64})
    pinned = opened.serialize()

    write_deltalake(table, pa.table({"a": [3]}), mode="append")
    DeltaTable(table).create_checkpoint()
    (table / "_delta_log" / f"{0:020d}.json").unlink()

    with patch.object(
        DeltaTable, "__init__", side_effect=AssertionError("legacy open")
    ):
        assert_frame_equal(
            pl.scan_delta(table).collect().sort("a"), pl.DataFrame({"a": [1, 2, 3]})
        )
        with pytest.raises(ComputeError, match="pinned Delta version 0 is unavailable"):
            pl.LazyFrame.deserialize(io.BytesIO(pinned)).collect()


@pytest.mark.usefixtures("installed_plugin")
def test_delta_native_pins_file_uri_symlink(tmp_path: Path) -> None:
    original = tmp_path / "original"
    replacement = tmp_path / "replacement"
    alias = tmp_path / "alias"
    create_dv_table_multi(original, [(pa.table({"a": [1, 2, 3]}), [0])])
    copytree(original, replacement)

    # Both tables have identical logs and filenames, including the table ID and
    # vector descriptor. Replacing the vector changes which rows survive the scan.
    [replacement_dv] = replacement.glob("deletion_vector*")
    dv, _ = serialize_dv([2])
    assert len(dv) + 1 == replacement_dv.stat().st_size
    replacement_dv.write_bytes(b"\x01" + dv)

    alias.symlink_to(original, target_is_directory=True)
    with patch.object(
        DeltaTable, "__init__", side_effect=AssertionError("legacy open")
    ):
        scan = pl.scan_delta(alias.as_uri())
        assert scan.collect_schema() == pl.Schema({"a": pl.Int64})
        serialized = scan.serialize()

        alias.unlink()
        alias.symlink_to(replacement, target_is_directory=True)
        restored = pl.LazyFrame.deserialize(io.BytesIO(serialized))
        expected = pl.DataFrame({"a": [2, 3]})
        assert_frame_equal(scan.collect(), expected)
        assert_frame_equal(restored.collect(), expected)
        assert_frame_equal(
            pl.scan_delta(alias.as_uri()).collect(), pl.DataFrame({"a": [1, 2]})
        )


@pytest.mark.usefixtures("installed_plugin")
@pytest.mark.parametrize("field", ["schema", "protocol"])
def test_delta_native_serialization_detects_changed_snapshot_metadata(
    table: Path, field: str
) -> None:
    opened = pl.scan_delta(table)
    assert opened.collect_schema() == pl.Schema({"a": pl.Int64})
    pinned = opened.serialize()

    log = table / "_delta_log" / f"{0:020d}.json"
    actions = [json.loads(line) for line in log.read_text().splitlines()]
    for action in actions:
        if field == "schema" and "metaData" in action:
            metadata = action["metaData"]
            schema = json.loads(metadata["schemaString"])
            schema["fields"].append(
                {"name": "b", "type": "long", "nullable": True, "metadata": {}}
            )
            metadata["schemaString"] = json.dumps(schema)
        if field == "protocol" and "protocol" in action:
            action["protocol"] = {
                "minReaderVersion": 3,
                "minWriterVersion": 7,
                "readerFeatures": ["deletionVectors"],
                "writerFeatures": ["deletionVectors"],
            }
    log.write_text("".join(json.dumps(action) + "\n" for action in actions))

    with (
        patch.object(DeltaTable, "__init__", side_effect=AssertionError("legacy open")),
        pytest.raises(ComputeError, match=rf"(?i){field}|changed"),
    ):
        pl.LazyFrame.deserialize(io.BytesIO(pinned)).collect_schema()


@pytest.mark.usefixtures("installed_plugin")
def test_delta_native_preflights_total_mask_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "dv"
    create_dv_table_multi(path, [(pa.table({"a": [1, 2]}), [0])] * 2)
    log = path / "_delta_log" / f"{1:020d}.json"
    actions = [json.loads(line) for line in log.read_text().splitlines()]
    for action in actions:
        if "add" in action:
            stats = json.loads(action["add"]["stats"])
            stats["numRecords"] = 1 << 30
            action["add"]["stats"] = json.dumps(stats)
    log.write_text("".join(json.dumps(action) + "\n" for action in actions))

    monkeypatch.setenv("POLARS_DELTA_PLANNER", "native")
    with pytest.raises(NotImplementedError, match=r"(?i)mask|128"):
        pl.scan_delta(path).collect_schema()
