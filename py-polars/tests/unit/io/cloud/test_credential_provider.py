import io
import os
import pickle
import sys
import threading
import uuid
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

import polars as pl
import polars.io.cloud.credential_provider
import polars.io.cloud.credential_provider._builder as credential_provider_builder
from polars.exceptions import ComputeError
from polars.io.cloud._utils import NoPickleOption
from polars.io.cloud.credential_provider._builder import (
    AutoInit,
    CredentialProviderBuilder,
    _init_credential_provider_builder,
)
from polars.io.cloud.credential_provider._providers import (
    CachedCredentialProvider,
    CachingCredentialProvider,
    UserProvidedGCPToken,
)
from tests.conftest import PlMonkeyPatch
from tests.unit.io.cloud.conftest import CountingS3


@pytest.mark.parametrize(
    "io_func",
    [
        *[pl.scan_parquet, pl.read_parquet],
        pl.scan_csv,
        *[pl.scan_ndjson, pl.read_ndjson],
        pl.scan_ipc,
    ],
)
def test_credential_provider_scan(io_func: Any, plmonkeypatch: PlMonkeyPatch) -> None:
    err_magic = "err_magic_3"

    def raises(*_: None, **__: None) -> None:
        raise AssertionError(err_magic)

    from polars.io.cloud.credential_provider._builder import CredentialProviderBuilder

    plmonkeypatch.setattr(CredentialProviderBuilder, "__init__", raises)

    with pytest.raises(AssertionError, match=err_magic):
        io_func("s3://bucket/path", credential_provider="auto")

    with pytest.raises(AssertionError, match=err_magic):
        io_func(
            "s3://bucket/path",
            credential_provider="auto",
            storage_options={"aws_region": "eu-west-1"},
        )

    # We can't test these with the `read_` functions as they end up executing
    # the query
    if io_func.__name__.startswith("scan_"):
        # Passing `None` should disable the automatic instantiation of
        # `CredentialProviderAWS`
        io_func("s3://bucket/path", credential_provider=None)

    err_magic = "err_magic_7"

    def raises_2() -> pl.CredentialProviderFunctionReturn:
        raise AssertionError(err_magic)

    with pytest.raises(AssertionError, match=err_magic):
        io_func("s3://bucket/path", credential_provider=raises_2).collect()


@pytest.mark.parametrize(
    ("provider_class", "path"),
    [
        (polars.io.cloud.credential_provider.CredentialProviderAWS, "s3://.../..."),
        (polars.io.cloud.credential_provider.CredentialProviderGCP, "gs://.../..."),
        (polars.io.cloud.credential_provider.CredentialProviderAzure, "az://.../..."),
    ],
)
def test_credential_provider_serialization_auto_init(
    provider_class: polars.io.cloud.credential_provider.CredentialProvider,
    path: str,
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    def raises_1(*a: Any, **kw: Any) -> None:
        msg = "err_magic_1"
        raise AssertionError(msg)

    plmonkeypatch.setattr(provider_class, "__init__", raises_1)

    # If this is not set we will get an error before hitting the credential
    # provider logic when polars attempts to retrieve the region from AWS.
    plmonkeypatch.setenv("AWS_REGION", "eu-west-1")

    # Credential provider should not be initialized during query plan construction.
    q = pl.scan_parquet(path)

    # Check baseline - query plan is configured to auto-initialize the credential
    # provider.
    with pytest.raises(AssertionError, match="err_magic_1"):
        q.collect()

    q = pickle.loads(pickle.dumps(q))

    def raises_2(*a: Any, **kw: Any) -> None:
        msg = "err_magic_2"
        raise AssertionError(msg)

    plmonkeypatch.setattr(provider_class, "__init__", raises_2)

    # Check that auto-initialization happens upon executing the deserialized
    # query.
    with pytest.raises(AssertionError, match="err_magic_2"):
        q.collect()


@pytest.mark.parametrize(
    ("path", "storage_options", "expected"),
    [
        (
            "s3://bucket/path",
            {"aws_profile": "p", "aws_region": "eu-west-1"},
            {
                "aws": {
                    "auto_init_unhandled_key": None,
                    "profile_name": "p",
                    "region_name": "eu-west-1",
                    "storage_options": {"region": "eu-west-1"},
                }
            },
        ),
        (
            "abfss://container@account.dfs.core.windows.net/path",
            {"azure_tenant_id": "t"},
            {"azure": {"storage_account": "account", "tenant_id": "t"}},
        ),
        ("gs://bucket/path", None, {"gcp": {}}),
        ("gs://bucket/path", {"token": "A"}, {"gcp_token": {"token": "A"}}),
    ],
)
def test_credential_provider_auto_init_plain_config(
    path: str,
    storage_options: dict[str, str] | None,
    expected: dict[str, Any],
) -> None:
    import json

    builder = _init_credential_provider_builder("auto", path, storage_options, "test")
    assert builder is not None

    config_json = builder._auto_init_config_json()
    assert config_json is not None
    assert json.loads(config_json) == expected

    v = AutoInit.from_config_json(config_json)
    assert isinstance(builder.credential_provider_init, AutoInit)
    assert v.cls is builder.credential_provider_init.cls
    assert v.kw == builder.credential_provider_init.kw
    assert v.to_config_json() == config_json

    # The query plan holds the plain config, not a pickled Python object.
    serialized = pl.scan_parquet(
        path, storage_options=storage_options, credential_provider="auto"
    ).serialize()
    ((kind, config),) = expected.items()
    assert b"AutoInit" in serialized
    assert kind.encode() in serialized
    assert all(k.encode() in serialized for k in config)
    assert b"CredentialProviderBuilder" not in serialized
    assert b"cloudpickle" not in serialized


def test_credential_provider_not_plain_config() -> None:
    builder = _init_credential_provider_builder(
        lambda: ({}, None), "s3://bucket/path", None, "test"
    )
    assert builder is not None
    assert builder._auto_init_config_json() is None

    # Arguments the Rust-side config doesn't hold must not be dropped.
    v = AutoInit(
        polars.io.cloud.credential_provider.CredentialProviderAWS,
        assume_role={"RoleArn": "..."},
    )
    assert v.to_config_json() is None
    assert CredentialProviderBuilder(v)._auto_init_config_json() is None


@pytest.mark.slow
def test_credential_provider_serialization_custom_provider() -> None:
    err_magic = "err_magic_3"

    class ErrCredentialProvider(pl.CredentialProvider):
        def __call__(self) -> pl.CredentialProviderFunctionReturn:
            raise AssertionError(err_magic)

    lf = pl.scan_parquet(
        "s3://bucket/path",
        storage_options={"region": "eu-west-1"},
        credential_provider=ErrCredentialProvider(),
    )
    serialized = lf.serialize()

    lf = pl.LazyFrame.deserialize(io.BytesIO(serialized))

    with pytest.raises(AssertionError, match=err_magic):
        lf.collect()


def test_credential_provider_gcp_skips_config_autoload(
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    plmonkeypatch.setenv("GOOGLE_SERVICE_ACCOUNT_PATH", "__non_existent")

    with pytest.raises(OSError, match="__non_existent"):
        pl.scan_parquet("gs://.../...", credential_provider=None).collect()

    err_magic = "err_magic_3"

    def raises() -> pl.CredentialProviderFunctionReturn:
        raise AssertionError(err_magic)

    with pytest.raises(AssertionError, match=err_magic):
        pl.scan_parquet("gs://.../...", credential_provider=raises).collect()


def test_credential_provider_aws_import_error_with_requested_profile(
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    def _session(self: Any) -> None:
        msg = "err_magic_3"
        raise ImportError(msg)

    plmonkeypatch.setattr(pl.CredentialProviderAWS, "_session", _session)
    plmonkeypatch.setenv("AWS_REGION", "eu-west-1")

    q = pl.scan_parquet(
        "s3://.../...",
        credential_provider=pl.CredentialProviderAWS(profile_name="test_profile"),
    )

    with pytest.raises(
        pl.exceptions.ComputeError,
        match=(
            "cannot load requested aws_profile 'test_profile': ImportError: err_magic_3"
        ),
    ):
        q.collect()

    q = pl.scan_parquet(
        "s3://.../...",
        storage_options={"aws_profile": "test_profile"},
    )

    with pytest.raises(
        pl.exceptions.ComputeError,
        match=(
            "cannot load requested aws_profile 'test_profile': ImportError: err_magic_3"
        ),
    ):
        q.collect()


@pytest.fixture
def isolated_aws_config(tmp_path: Path, plmonkeypatch: PlMonkeyPatch) -> Path:
    import botocore.session

    for name in tuple(os.environ):
        if name.startswith("AWS_"):
            plmonkeypatch.delenv(name)

    config_path = tmp_path / "aws-config"
    config_path.touch()
    credentials_path = tmp_path / "aws-credentials"
    credentials_path.touch()

    plmonkeypatch.setenv("AWS_CONFIG_FILE", str(config_path))
    plmonkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(credentials_path))
    plmonkeypatch.setattr(
        botocore.session.Session,
        "get_credentials",
        Mock(side_effect=AssertionError("endpoint resolution loaded credentials")),
    )
    return config_path


def _build_aws_provider(
    storage_options: dict[str, str],
    credential_provider: Any = "auto",
) -> pl.CredentialProviderAWS:
    builder = _init_credential_provider_builder(
        credential_provider,
        "s3://bucket/path",
        storage_options=storage_options,
        caller_name="test",
    )
    assert builder is not None
    provider = builder.build_credential_provider()
    assert isinstance(provider, pl.CredentialProviderAWS)
    return provider


@pytest.mark.parametrize(
    ("region", "dns_suffix"),
    [
        ("cn-north-1", "amazonaws.com.cn"),
        ("cn-northwest-1", "amazonaws.com.cn"),
        ("eu-isoe-west-1", "cloud.adc-e.uk"),
        ("eu-west-1", "amazonaws.com"),
        ("eusc-de-east-1", "amazonaws.eu"),
        ("me-central-1", "amazonaws.com"),
        ("us-iso-east-1", "c2s.ic.gov"),
        ("us-isob-east-1", "sc2s.sgov.gov"),
        ("us-isof-south-1", "csp.hci.ic.gov"),
        ("unknown", None),
        (None, None),
    ],
)
def test_credential_provider_aws_resolves_region_endpoint(
    region: str | None,
    dns_suffix: str | None,
    isolated_aws_config: Path,
) -> None:
    options = pl.CredentialProviderAWS(region_name=region)._storage_update_options()
    expected = {} if region is None else {"region": region}
    if dns_suffix is not None:
        expected["endpoint_url"] = f"https://s3.{region}.{dns_suffix}"
    assert options == expected


def test_credential_provider_aws_resolves_profile_region(
    isolated_aws_config: Path,
) -> None:
    isolated_aws_config.write_text("[profile china]\nregion = cn-north-1\n")
    assert pl.CredentialProviderAWS(profile_name="china")._storage_update_options() == {
        "region": "cn-north-1",
        "endpoint_url": "https://s3.cn-north-1.amazonaws.com.cn",
    }


@pytest.mark.parametrize(
    "endpoint_variable",
    ["AWS_ENDPOINT", "AWS_ENDPOINT_URL", "AWS_ENDPOINT_URL_S3"],
)
def test_credential_provider_aws_preserves_native_endpoint(
    endpoint_variable: str,
    isolated_aws_config: Path,
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    plmonkeypatch.setenv("AWS_DEFAULT_REGION", "cn-north-1")
    plmonkeypatch.setenv(endpoint_variable, "http://native")
    assert pl.CredentialProviderAWS()._storage_update_options() == {
        "region": "cn-north-1"
    }


@pytest.mark.parametrize(
    ("storage_options", "environment", "expected_region"),
    [
        ({"region": "cn-northwest-1"}, ("AWS_REGION", "eu-west-1"), "cn-northwest-1"),
        ({"default_region": "eu-west-1"}, ("AWS_REGION", "cn-north-1"), "cn-north-1"),
        (
            {"default_region": "cn-north-1"},
            ("AWS_DEFAULT_REGION", "eu-west-1"),
            "eu-west-1",
        ),
        ({"default_region": "cn-north-1"}, None, "cn-north-1"),
    ],
)
def test_credential_provider_aws_region_precedence(
    storage_options: dict[str, str],
    environment: tuple[str, str] | None,
    expected_region: str,
    isolated_aws_config: Path,
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    if environment is not None:
        plmonkeypatch.setenv(*environment)

    options = _build_aws_provider(storage_options)._storage_update_options()
    assert options["region"] == expected_region
    assert options["endpoint_url"].startswith(f"https://s3.{expected_region}.")


def test_credential_provider_aws_virtual_hosted_style(
    isolated_aws_config: Path,
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    plmonkeypatch.setenv("AWS_REGION", "cn-north-1")
    plmonkeypatch.setenv("AWS_VIRTUAL_HOSTED_STYLE_REQUEST", "true")
    assert pl.CredentialProviderAWS()._storage_update_options() == {
        "region": "cn-north-1"
    }
    assert (
        _build_aws_provider(
            {"region": "cn-north-1", "virtual_hosted_style_request": "false"}
        )
        ._storage_update_options()["endpoint_url"]
        .endswith(".amazonaws.com.cn")
    )


@pytest.mark.parametrize(
    "endpoint_key",
    [
        "aws_endpoint",
        "aws_endpoint_url",
        "aws_endpoint_url_s3",
        "endpoint",
        "endpoint_url",
    ],
)
def test_credential_provider_aws_storage_endpoint_precedence(
    endpoint_key: str,
    isolated_aws_config: Path,
) -> None:
    provider = _build_aws_provider(
        {"region": "cn-north-1", endpoint_key: "http://storage"}
    )
    assert provider._storage_update_options() == {}


@pytest.mark.parametrize("provider_source", ["argument", "default"])
def test_credential_provider_aws_binds_storage_region(
    provider_source: str,
    isolated_aws_config: Path,
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    original = pl.CredentialProviderAWS(region_name="cn-north-1")
    credential_provider: Any = original
    if provider_source == "default":
        plmonkeypatch.setattr(
            credential_provider_builder, "DEFAULT_CREDENTIAL_PROVIDER", original
        )
        credential_provider = "auto"

    provider = _build_aws_provider({"region": "eu-west-1"}, credential_provider)
    assert provider is not original
    assert original.region_name == "cn-north-1"
    assert provider._storage_update_options()["endpoint_url"] == (
        "https://s3.eu-west-1.amazonaws.com"
    )


@pytest.mark.slow
@pytest.mark.write_disk
def test_credential_provider_aws_endpoint_url_scan_no_parameters(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    tmp_path.mkdir(exist_ok=True)

    _set_default_credentials(tmp_path, plmonkeypatch)
    cfg_file_path = tmp_path / "config"

    plmonkeypatch.setenv("AWS_CONFIG_FILE", str(cfg_file_path))
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")

    cfg_file_path.write_text("""\
[default]
endpoint_url = http://localhost:333
""")

    # Scan with no parameters should load via CredentialProviderAWS. Polars
    # config keys like `max_retries` don't count, as the provider ignores them.
    q = pl.scan_parquet("s3://.../...", storage_options={"max_retries": 0})

    capfd.readouterr()

    with pytest.raises(IOError, match=r"Error performing \w+ http://localhost:333"):
        q.collect()

    capture = capfd.readouterr().err
    lines = capture.splitlines()

    assert "[CredentialProviderAWS]: Loaded endpoint_url: http://localhost:333" in lines


@pytest.mark.slow
@pytest.mark.write_disk
def test_credential_provider_aws_endpoint_url_serde(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    tmp_path.mkdir(exist_ok=True)

    _set_default_credentials(tmp_path, plmonkeypatch)
    cfg_file_path = tmp_path / "config"

    plmonkeypatch.setenv("AWS_CONFIG_FILE", str(cfg_file_path))
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")

    cfg_file_path.write_text("""\
[default]
endpoint_url = http://localhost:333
""")

    q = pl.scan_parquet("s3://.../...", storage_options={"max_retries": 0})
    q = pickle.loads(pickle.dumps(q))

    cfg_file_path.write_text("""\
[default]
endpoint_url = http://localhost:777
""")

    capfd.readouterr()

    with pytest.raises(IOError, match=r"Error performing \w+ http://localhost:777"):
        q.collect()


@pytest.mark.slow
@pytest.mark.write_disk
def test_credential_provider_aws_endpoint_url_with_storage_options(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    tmp_path.mkdir(exist_ok=True)

    _set_default_credentials(tmp_path, plmonkeypatch)
    cfg_file_path = tmp_path / "config"

    plmonkeypatch.setenv("AWS_CONFIG_FILE", str(cfg_file_path))
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")

    cfg_file_path.write_text("""\
[default]
endpoint_url = http://localhost:333
""")

    # Previously we would not initialize a credential provider at all if secrets
    # were given under `storage_options`. Now we always initialize so that we
    # can load the `endpoint_url`, but we decide at the very last second whether
    # to also retrieve secrets using the credential provider.
    q = pl.scan_parquet(
        "s3://.../...",
        storage_options={
            "aws_access_key_id": "...",
            "aws_secret_access_key": "...",
            "max_retries": 0,
        },
    )

    with pytest.raises(IOError, match=r"Error performing \w+ http://localhost:333"):
        q.collect()

    capture = capfd.readouterr().err
    lines = capture.splitlines()

    assert (
        "[CredentialProviderAWS]: Will not be used as a provider: unhandled key "
        "in storage_options: 'aws_secret_access_key'"
    ) in lines
    assert "[CredentialProviderAWS]: Loaded endpoint_url: http://localhost:333" in lines


@pytest.mark.parametrize(
    "storage_options",
    [
        {"aws_endpoint_url": "http://localhost:777"},
        {
            "aws_access_key_id": "...",
            "aws_secret_access_key": "...",
            "aws_endpoint_url": "http://localhost:777",
        },
    ],
)
@pytest.mark.slow
@pytest.mark.write_disk
def test_credential_provider_aws_endpoint_url_passed_in_storage_options(
    storage_options: dict[str, str],
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    tmp_path.mkdir(exist_ok=True)

    _set_default_credentials(tmp_path, plmonkeypatch)
    cfg_file_path = tmp_path / "config"
    plmonkeypatch.setenv("AWS_CONFIG_FILE", str(cfg_file_path))

    cfg_file_path.write_text("""\
[default]
endpoint_url = http://localhost:333
""")

    q = pl.scan_parquet("s3://.../...", storage_options={"max_retries": 0})

    with pytest.raises(IOError, match=r"Error performing \w+ http://localhost:333"):
        q.collect()

    # An endpoint_url passed in `storage_options` should take precedence.
    q = pl.scan_parquet(
        "s3://.../...",
        storage_options={**storage_options, "max_retries": 0},
    )

    with pytest.raises(IOError, match=r"Error performing \w+ http://localhost:777"):
        q.collect()


def _set_default_credentials(tmp_path: Path, plmonkeypatch: PlMonkeyPatch) -> None:
    creds_file_path = tmp_path / "credentials"

    creds_file_path.write_text("""\
[default]
aws_access_key_id=Z
aws_secret_access_key=Z
""")

    plmonkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(creds_file_path))


@pytest.mark.slow
def test_credential_provider_python_builder_cache(
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    # Tests caching of building credential providers.
    def dummy_static_aws_credentials(*a: Any, **kw: Any) -> Any:
        return {
            "aws_access_key_id": "...",
            "aws_secret_access_key": "...",
        }, None

    with plmonkeypatch.context() as cx:
        provider_init = Mock(wraps=pl.CredentialProviderAWS.__init__)

        cx.setattr(
            pl.CredentialProviderAWS,
            "__init__",
            lambda *a, **kw: provider_init(*a, **kw),
        )

        # Other code in this process may also build AWS providers, so only count
        # the profiles used here.
        def init_count() -> int:
            return sum(
                c.kwargs.get("profile_name") in ("A", "B")
                for c in provider_init.call_args_list
            )

        cx.setattr(
            pl.CredentialProviderAWS,
            "retrieve_credentials_impl",
            dummy_static_aws_credentials,
        )

        # Ensure we are building a new query every time.
        def get_q() -> pl.LazyFrame:
            return pl.scan_parquet(
                "s3://.../...",
                storage_options={
                    "aws_profile": "A",
                    "aws_endpoint_url": "http://localhost",
                    "max_retries": 0,
                },
                credential_provider="auto",
            )

        assert init_count() == 0

        with pytest.raises(OSError):
            get_q().collect()

        assert init_count() == 1

        with pytest.raises(OSError):
            get_q().collect()

        assert init_count() == 1

        with pytest.raises(OSError):
            pl.scan_parquet(
                "s3://.../...",
                storage_options={
                    "aws_profile": "B",
                    "aws_endpoint_url": "http://localhost",
                    "max_retries": 0,
                },
                credential_provider="auto",
            ).collect()

        assert init_count() == 2

        with pytest.raises(OSError):
            get_q().collect()

        assert init_count() == 2

        cx.setenv("POLARS_CREDENTIAL_PROVIDER_BUILDER_CACHE_SIZE", "0")

        with pytest.raises(OSError):
            get_q().collect()

        # Note: Increments by 1
        # +0 due to Rust-side object store cache-hit on build
        # +1 due to Rust-side object store rebuilding on error

        assert init_count() == 3

        with pytest.raises(OSError):
            get_q().collect()

        assert init_count() == 4

    with plmonkeypatch.context() as cx:
        cx.setenv("POLARS_VERBOSE", "1")
        builder = _init_credential_provider_builder(
            "auto",
            "s3://.../...",
            None,
            "test",
        )
        assert builder is not None

        capfd.readouterr()

        builder.build_credential_provider()
        builder.build_credential_provider()

        capture = capfd.readouterr().err

        # Ensure cache key is memoized on generation
        assert capture.count("AutoInit cache key") == 1

        pickle.loads(pickle.dumps(builder)).build_credential_provider()

        capture = capfd.readouterr().err

        # Ensure cache key is not serialized
        assert capture.count("AutoInit cache key") == 1


@pytest.mark.slow
def test_credential_provider_python_credentials_cache(
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    credentials_func = Mock(
        wraps=lambda: (
            {
                "aws_access_key_id": "...",
                "aws_secret_access_key": "...",
            },
            None,
        )
    )

    plmonkeypatch.setattr(
        pl.CredentialProviderAWS,
        "retrieve_credentials_impl",
        credentials_func,
    )

    assert credentials_func.call_count == 0

    provider = pl.CredentialProviderAWS()

    provider()
    assert credentials_func.call_count == 1

    provider()
    assert credentials_func.call_count == 1

    plmonkeypatch.setenv("POLARS_DISABLE_PYTHON_CREDENTIAL_CACHING", "1")

    provider()
    assert credentials_func.call_count == 2

    provider()
    assert credentials_func.call_count == 3

    plmonkeypatch.delenv("POLARS_DISABLE_PYTHON_CREDENTIAL_CACHING")

    provider()
    assert credentials_func.call_count == 4

    provider()
    assert credentials_func.call_count == 4

    assert provider._cached_credentials.get() is not None
    assert pickle.loads(pickle.dumps(provider))._cached_credentials.get() is None

    assert provider() == (
        {
            "aws_access_key_id": "...",
            "aws_secret_access_key": "...",
        },
        None,
    )

    provider()[0]["A"] = "A"

    assert provider() == (
        {
            "aws_access_key_id": "...",
            "aws_secret_access_key": "...",
        },
        None,
    )


def test_no_pickle_option() -> None:
    v = NoPickleOption(3)
    assert v.get() == 3

    out = pickle.loads(pickle.dumps(v))

    assert out.get() is None


@pytest.mark.write_disk
def test_credential_provider_aws_expiry(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    credential_file_path = tmp_path / "credentials.json"

    credential_file_path.write_text(
        """\
{
    "Version": 1,
    "AccessKeyId": "123",
    "SecretAccessKey": "456",
    "SessionToken": "789",
    "Expiration": "2099-01-01T00:00:00+00:00"
}
"""
    )

    cfg_file_path = tmp_path / "config"

    credential_file_path_str = str(credential_file_path).replace("\\", "/")

    cfg_file_path.write_text(f"""\
[profile cred_process]
credential_process = "{sys.executable}" -c "from pathlib import Path; print(Path('{credential_file_path_str}').read_text())"
""")

    plmonkeypatch.setenv("AWS_CONFIG_FILE", str(cfg_file_path))

    creds, expiry = pl.CredentialProviderAWS(profile_name="cred_process")()

    assert creds == {
        "aws_access_key_id": "123",
        "aws_secret_access_key": "456",
        "aws_session_token": "789",
    }

    assert expiry is not None

    assert datetime.fromtimestamp(expiry, tz=UTC) == datetime.fromisoformat(
        "2099-01-01T00:00:00+00:00"
    )

    credential_file_path.write_text(
        """\
{
    "Version": 1,
    "AccessKeyId": "...",
    "SecretAccessKey": "...",
    "SessionToken": "..."
}
"""
    )

    creds, expiry = pl.CredentialProviderAWS(profile_name="cred_process")()

    assert creds == {
        "aws_access_key_id": "...",
        "aws_secret_access_key": "...",
        "aws_session_token": "...",
    }

    assert expiry is None


@pytest.mark.slow
@pytest.mark.parametrize(
    (
        "credential_provider_class",
        "scan_path",
        "initial_credentials",
        "updated_credentials",
    ),
    [
        (
            pl.CredentialProviderAWS,
            "s3://.../...",
            {"aws_access_key_id": "initial", "aws_secret_access_key": "initial"},
            {"aws_access_key_id": "updated", "aws_secret_access_key": "updated"},
        ),
        (
            pl.CredentialProviderAzure,
            "abfss://container@storage_account.dfs.core.windows.net/bucket",
            {"bearer_token": "initial"},
            {"bearer_token": "updated"},
        ),
        (
            pl.CredentialProviderGCP,
            "gs://.../...",
            {"bearer_token": "initial"},
            {"bearer_token": "updated"},
        ),
    ],
)
def test_credential_provider_rebuild_clears_cache(
    credential_provider_class: type[CachingCredentialProvider],
    scan_path: str,
    initial_credentials: dict[str, str],
    updated_credentials: dict[str, str],
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    assert initial_credentials != updated_credentials

    plmonkeypatch.setattr(
        credential_provider_class,
        "retrieve_credentials_impl",
        lambda *_: (initial_credentials, None),
    )

    storage_options: dict[str, Any] = {"max_retries": 0}
    if credential_provider_class == pl.CredentialProviderAWS:
        storage_options["aws_endpoint_url"] = "http://localhost:333"

    builder = _init_credential_provider_builder(
        "auto",
        scan_path,
        storage_options=storage_options,
        caller_name="test",
    )

    assert builder is not None

    # This is a separate one for testing local to this function.
    provider_local = credential_provider_class()

    # Set the cache
    provider_local()

    # Now update the retrieval function to return updated credentials.
    plmonkeypatch.setattr(
        credential_provider_class,
        "retrieve_credentials_impl",
        lambda *_: (updated_credentials, None),
    )

    # Despite "retrieve_credentials_impl" being updated, the providers should
    # still return the initial credentials, as they were cached with an expiry
    # of None.
    assert provider_local() == (initial_credentials, None)

    q = pl.scan_parquet(
        scan_path,
        storage_options=storage_options,
        credential_provider="auto",
    )

    with pytest.raises(OSError):
        q.collect()

    provider_at_scan = builder.build_credential_provider()

    assert provider_at_scan is not None
    assert provider_at_scan() == (updated_credentials, None)

    assert provider_local() == (initial_credentials, None)

    provider_local.clear_cached_credentials()

    assert provider_local() == (updated_credentials, None)


def test_gcp_token_with_client_options() -> None:
    # client options, with or without the prefix, don't conflict with a token
    for key in (
        "timeout",
        "google_timeout",
        "google_proxy_url",
        "google_base_url",
        "read_timeout",
        "google_read_timeout",
        "google_randomize_addresses",
        "disable_system_certificates",
    ):
        builder = _init_credential_provider_builder(
            "auto", "gs://bucket/a.parquet", {"bearer_token": "A", key: "x"}, "test"
        )
        assert builder is not None
        assert isinstance(builder.credential_provider_init, AutoInit)
        assert builder.credential_provider_init.cls is UserProvidedGCPToken

    # without a token they leave the credentials to the rust side, as before
    path = "gs://bucket/a.parquet"
    for key in ("google_timeout", "read_timeout"):
        assert _init_credential_provider_builder("auto", path, {key: "x"}, "t") is None

    # a credential next to the token still does
    with pytest.raises(ValueError, match="cannot combine token"):
        _init_credential_provider_builder(
            "auto",
            "gs://bucket/a.parquet",
            {"bearer_token": "A", "google_service_account": "sa.json"},
            "test",
        )


def test_user_gcp_token_provider(
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    provider = UserProvidedGCPToken("A")
    assert provider() == ({"bearer_token": "A"}, None)
    plmonkeypatch.setenv("POLARS_DISABLE_PYTHON_CREDENTIAL_CACHING", "1")
    assert provider() == ({"bearer_token": "A"}, None)


def test_auto_init_cache_key_memoize(plmonkeypatch: PlMonkeyPatch) -> None:
    get_cache_key_impl = Mock(wraps=AutoInit.get_cache_key_impl)
    plmonkeypatch.setattr(
        AutoInit,
        "get_cache_key_impl",
        lambda *a, **kw: get_cache_key_impl(*a, **kw),
    )

    v = AutoInit(int)

    assert get_cache_key_impl.call_count == 0

    v.get_or_init_cache_key()
    assert get_cache_key_impl.call_count == 1

    v.get_or_init_cache_key()
    assert get_cache_key_impl.call_count == 1


def test_cached_credential_provider_returns_copied_creds() -> None:
    provider_func = Mock(wraps=lambda: ({"A": "A"}, None))
    provider = CachedCredentialProvider(provider_func)

    assert provider_func.call_count == 0

    provider()
    assert provider() == ({"A": "A"}, None)

    assert provider_func.call_count == 1

    provider()[0]["B"] = "B"

    assert provider() == ({"A": "A"}, None)

    assert provider_func.call_count == 1


@pytest.mark.parametrize(
    "partition_target",
    [
        pl.PartitionBy("s3://.../...", key=""),
    ],
)
def test_credential_provider_init_from_partition_target(
    partition_target: pl.PartitionBy,
) -> None:
    assert isinstance(
        _init_credential_provider_builder(
            "auto",
            partition_target,
            None,
            "test",
        ),
        CredentialProviderBuilder,
    )


@pytest.mark.slow
def test_cache_user_credential_provider(plmonkeypatch: PlMonkeyPatch) -> None:
    user_provider = Mock(
        return_value=(
            {"aws_access_key_id": "...", "aws_secret_access_key": "..."},
            None,
        )
    )

    def get_q() -> pl.LazyFrame:
        return pl.scan_parquet(
            "s3://.../...",
            storage_options={
                "aws_endpoint_url": "http://localhost:333",
                "max_retries": 0,
            },
            credential_provider=user_provider,
        )

    assert user_provider.call_count == 0

    with pytest.raises(OSError, match="http://localhost:333"):
        get_q().collect()

    # 1x build (Rust object_store cache_miss) + 1x rebuild on error
    assert user_provider.call_count == 2

    with pytest.raises(OSError, match="http://localhost:333"):
        get_q().collect()

    # 0x build (Rust object_store cache_hit) + 1x rebuild on error
    assert user_provider.call_count == 3

    plmonkeypatch.setenv("POLARS_CREDENTIAL_PROVIDER_BUILDER_CACHE_SIZE", "0")

    with pytest.raises(OSError, match="http://localhost:333"):
        get_q().collect()

    # 0x build (Rust object_store cache_hit) + 1x rebuild on error
    assert user_provider.call_count == 4


@pytest.mark.slow
def test_credential_provider_global_config(plmonkeypatch: PlMonkeyPatch) -> None:
    import polars as pl
    import polars.io.cloud.credential_provider._builder

    plmonkeypatch.setattr(
        polars.io.cloud.credential_provider._builder,
        "DEFAULT_CREDENTIAL_PROVIDER",
        None,
    )

    provider = Mock(
        return_value=(
            {"aws_access_key_id": "...", "aws_secret_access_key": "..."},
            None,
        )
    )

    pl.Config.set_default_credential_provider(provider)

    plmonkeypatch.setenv("AWS_ACCESS_KEY_ID", "...")
    plmonkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "...")

    storage_options = {"aws_endpoint_url": "http://localhost:333", "max_retries": 0}

    def get_q() -> pl.LazyFrame:
        return pl.scan_parquet("s3://.../...", storage_options=storage_options)

    def get_q_disable_cred_provider() -> pl.LazyFrame:
        return pl.scan_parquet(
            "s3://.../...",
            credential_provider=None,
            storage_options=storage_options,
        )

    assert provider.call_count == 0

    with pytest.raises(OSError, match="http://localhost:333"):
        get_q().collect()

    assert provider.call_count == 2

    with pytest.raises(OSError, match="http://localhost:333"):
        get_q_disable_cred_provider().collect()

    assert provider.call_count == 2

    with pytest.raises(OSError, match="http://localhost:333"):
        get_q().collect()

    assert provider.call_count == 3

    pl.Config.set_default_credential_provider("auto")

    with pytest.raises(OSError, match="http://localhost:333"):
        get_q().collect()

    assert provider.call_count == 3

    err_magic = "err_magic_3"

    def raises(*_: None, **__: None) -> None:
        raise AssertionError(err_magic)

    plmonkeypatch.setattr(CredentialProviderBuilder, "__init__", raises)

    with pytest.raises(AssertionError, match=err_magic):
        get_q().collect()

    pl.Config.set_default_credential_provider(None)

    with pytest.raises(OSError, match="http://localhost:333"):
        get_q().collect()


@pytest.mark.slow
def test_cache_user_credential_provider_pickle(
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")

    plmonkeypatch.setenv("AWS_ACCESS_KEY_ID", "...")
    plmonkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "...")
    plmonkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")

    prefix = uuid.uuid4()

    q = pl.scan_parquet(
        f"s3://{prefix}/...",
        storage_options={
            "aws_endpoint_url": "http://localhost:333",
            "max_retries": 0,
        },
        credential_provider="auto",
    )

    capfd.readouterr()

    with pytest.raises(OSError, match="http://localhost:333"):
        q.collect()
    capture = capfd.readouterr().err
    assert capture.count("build object-store") == 2  # build + rebuild

    q = pickle.loads(pickle.dumps(q))

    capfd.readouterr()
    with pytest.raises(OSError, match="http://localhost:333"):
        q.collect()
    capture = capfd.readouterr().err
    assert capture.count("build object-store") == 1  # rebuild only


def _process_profile_bucket(
    s3: CountingS3, tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> str:
    """A new bucket with `f.parquet`, read through a `credential_process` profile."""
    for name in [name for name in os.environ if name.startswith("AWS_")]:
        plmonkeypatch.delenv(name)
    # Providers that other tests built for the same config are not reused.
    plmonkeypatch.setenv("POLARS_CREDENTIAL_PROVIDER_BUILDER_CACHE_SIZE", "0")
    credentials = tmp_path / "credentials.json"
    credentials.write_text(
        '{"Version": 1, "AccessKeyId": "process-key", "SecretAccessKey": "x"}'
    )
    program = f"print(open('{credentials.as_posix()}').read())"
    config = tmp_path / "config"
    config.write_text(
        f"[profile p]\nregion = us-east-1\nendpoint_url = {s3.endpoint}\n"
        f'credential_process = "{sys.executable}" -c "{program}"\n'
    )
    plmonkeypatch.setenv("AWS_CONFIG_FILE", str(config))
    plmonkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "absent"))
    plmonkeypatch.setenv("AWS_PROFILE", "p")

    bucket = f"b{uuid.uuid4().hex}"
    s3.client.create_bucket(Bucket=bucket)
    f = io.BytesIO()
    pl.DataFrame({"a": [1]}).write_parquet(f)
    s3.client.put_object(Bucket=bucket, Key="f.parquet", Body=f.getvalue())
    return bucket


@pytest.mark.write_disk
def test_sql_reads_aws_profile_through_boto3(
    s3: CountingS3, tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    bucket = _process_profile_bucket(s3, tmp_path, plmonkeypatch)
    logins: set[str] = set()
    s3.on_request = lambda environ: logins.add(environ.get("HTTP_AUTHORIZATION", ""))

    s3.client.put_object_acl(Bucket=bucket, Key="f.parquet", ACL="public-read")
    local = tmp_path / "local.parquet"
    pl.DataFrame({"a": [1]}).write_parquet(local)
    path = f"s3://{bucket}/f.parquet"
    url = f"https://{bucket}.s3.us-east-1.amazonaws.com/f.parquet"
    for paths, expected in [
        (f"'{path}'", [1]),
        (f"'{url}'", [1]),
        (f"['{path}', '{url}']", [1, 1]),
        # The last one is a plain web address, read without a login.
        (f"['{url}', '{s3.endpoint}/{bucket}/f.parquet']", [1, 1]),
        (f"['{path}', '{local.as_uri()}']", [1, 1]),
        (f"['{local.as_uri()}', '{path}']", [1, 1]),
    ]:
        logins.clear()
        sql = f"SELECT * FROM read_parquet({paths})"
        out = pl.SQLContext().execute(sql, eager=True)
        assert out["a"].to_list() == expected
        if s3.endpoint in paths:
            logins.remove("")
        assert logins
        assert all("Credential=process-key/" in login for login in logins)

    # Without a provider, by choice, also for the cached store.
    sql = f"SELECT * FROM read_parquet('{path}')"
    with pl.Config() as config_context:
        config_context.set_default_credential_provider(None)
        with pytest.raises(ComputeError, match="`credential_process`"):
            pl.SQLContext().execute(sql, eager=True)
    assert pl.SQLContext().execute(sql, eager=True)["a"].to_list() == [1]


def test_sql_takes_s3_endpoint_from_region_of_url(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("boto3")
    for name in [name for name in os.environ if name.startswith("AWS_")]:
        plmonkeypatch.delenv(name)
    plmonkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "absent"))
    plmonkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "absent"))
    plmonkeypatch.setenv("AWS_ACCESS_KEY_ID", "x")
    plmonkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "x")
    plmonkeypatch.setenv("AWS_REGION", "us-east-1")
    # No request leaves the machine.
    plmonkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    plmonkeypatch.setenv("POLARS_CLOUD_MAX_RETRIES", "0")
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    for other in ["", "'s3://{}/f.parquet', "]:
        bucket = f"b{uuid.uuid4().hex}"
        url = f"https://{bucket}.s3.eu-west-1.amazonaws.com/f.parquet"
        paths = f"[{other.format(bucket)}'{url}']"
        with pytest.raises(OSError):
            pl.sql(f"SELECT * FROM read_parquet({paths})", eager=True)
        err = capfd.readouterr().err
        assert "Resolved endpoint_url: https://s3.eu-west-1.amazonaws.com" in err


def test_sql_keeps_error_of_failed_login(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    pytest.importorskip("boto3")
    exceptions = pytest.importorskip("botocore.exceptions")
    for name in [name for name in os.environ if name.startswith("AWS_")]:
        plmonkeypatch.delenv(name)
    plmonkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "absent"))
    plmonkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "absent"))
    plmonkeypatch.setenv("AWS_PROFILE", "undefined")
    path = f"s3://b{uuid.uuid4().hex}/f.parquet"
    with pytest.raises(exceptions.ProfileNotFound):
        pl.scan_parquet(path).collect()
    # An exception that takes no message, so it cannot name the statement.
    with pytest.raises(exceptions.ProfileNotFound):
        pl.sql(f"SELECT * FROM read_parquet('{path}')", eager=True)


@pytest.mark.write_disk
def test_sql_plan_keeps_default_credential_provider(
    s3: CountingS3, tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    bucket = _process_profile_bucket(s3, tmp_path, plmonkeypatch)
    sql = f"SELECT * FROM read_parquet('s3://{bucket}/f.parquet')"
    lf = pl.SQLContext().execute(sql)
    pickled = pickle.dumps(lf)
    with pl.Config() as config_context:
        config_context.set_default_credential_provider(None)
        unset = pl.SQLContext().execute(sql)
        assert lf.collect()["a"].to_list() == [1]
        assert pickle.loads(pickled).collect()["a"].to_list() == [1]
    with pytest.raises(ComputeError, match="`credential_process`"):
        unset.collect()


@pytest.mark.write_disk
def test_sql_uses_custom_default_credential_provider(
    s3: CountingS3, plmonkeypatch: PlMonkeyPatch
) -> None:
    for name in [name for name in os.environ if name.startswith("AWS_")]:
        plmonkeypatch.delenv(name)
    plmonkeypatch.setenv("AWS_ENDPOINT_URL", s3.endpoint)
    plmonkeypatch.setenv("AWS_REGION", "us-east-1")
    bucket = f"b{uuid.uuid4().hex}"
    s3.client.create_bucket(Bucket=bucket)
    s3.client.put_object(Bucket=bucket, Key="f.csv", Body=b"a\n1\n")
    f = io.BytesIO()
    pl.DataFrame({"a": [1]}).write_parquet(f)
    s3.client.put_object(Bucket=bucket, Key="f.data", Body=f.getvalue())
    logins: list[str] = []
    s3.on_request = lambda environ: logins.append(environ["HTTP_AUTHORIZATION"])

    class Provider:
        def __init__(self) -> None:
            self.lock = threading.Lock()  # Cannot be pickled.

        def __call__(self) -> pl.CredentialProviderFunctionReturn:
            return {
                "aws_access_key_id": "custom-key",
                "aws_secret_access_key": "x",
            }, None

    csv = f"read_csv('s3://{bucket}/f.csv')"
    ctx = pl.SQLContext(t=pl.LazyFrame(schema={"a": pl.Int64}))
    with pl.Config() as config_context:
        config_context.set_default_credential_provider(Provider())
        # A query that has no use for the provider pickles.
        for sql in [
            "SELECT * FROM t",
            "SELECT * FROM read_csv('local.csv', null_values => 's3://none')",
            "SELECT * FROM read_csv('https://example.com/f.csv')",
        ]:
            pickle.dumps(ctx.execute(sql))
        ctx.execute(f"CREATE VIEW v AS SELECT * FROM {csv}")
        for sql in [
            f"SELECT * FROM 's3://{bucket}/f.csv'",
            f"SELECT * FROM t WHERE a IN (SELECT a FROM {csv})",
            f"WITH c AS (SELECT * FROM {csv}) SELECT * FROM c",
            f"SELECT * FROM t UNION ALL SELECT * FROM {csv}",
            "SELECT * FROM v",
            f"SELECT * FROM {csv} WHERE a = $1",
            f"COPY t FROM 's3://{bucket}/f.csv' (HEADER)",
            f"COPY t FROM 's3://{bucket}/f.data' (FORMAT parquet)",
            f"COPY (SELECT 1 AS a) TO 's3://{bucket}/out.parquet'",
        ]:
            logins.clear()
            params = [1] if "$1" in sql else None
            ctx.execute(sql, params=params, eager=True)
            assert logins, sql
            assert all("Credential=custom-key/" in login for login in logins), sql


@pytest.mark.parametrize("cloud", ["azure", "azure host", "google"])
def test_sql_uses_storage_key_of_environment(
    cloud: str, plmonkeypatch: PlMonkeyPatch
) -> None:
    pytest.importorskip("google.auth" if cloud == "google" else "azure.identity")
    logins: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self) -> None:
            logins.append(self.headers.get("Authorization", ""))
            self.send_error(404)

        do_GET = do_HEAD

        def log_message(self, format: str, *args: Any) -> None:
            pass

    for name in [n for n in os.environ if n.startswith(("AZURE_", "GOOGLE_"))]:
        plmonkeypatch.delenv(name)
    name = f"n{uuid.uuid4().hex[:12]}"
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        if cloud != "google":
            path = f"az://{name}/f.parquet"
            if cloud == "azure host":
                path = f"abfss://c@{name}.blob.core.windows.net/f.parquet"
            login = f"SharedKey {name}:"
            plmonkeypatch.setenv("AZURE_STORAGE_ACCOUNT_NAME", name)
            plmonkeypatch.setenv("AZURE_STORAGE_ACCOUNT_KEY", "a2V5")
            plmonkeypatch.setenv("AZURE_STORAGE_ENDPOINT", url)
            plmonkeypatch.setenv("AZURE_ALLOW_HTTP", "true")
        else:
            path = f"gs://{name}/f.parquet"
            login = "Bearer env-token"
            plmonkeypatch.setenv("GOOGLE_BEARER_TOKEN", "env-token")
            plmonkeypatch.setenv("GOOGLE_BASE_URL", url)
            plmonkeypatch.setenv("GOOGLE_ALLOW_HTTP", "true")
        with pytest.raises(FileNotFoundError):
            pl.sql(f"SELECT * FROM read_parquet('{path}')", eager=True)
    finally:
        server.shutdown()
        server.server_close()
    assert logins
    assert all(sent.startswith(login) for sent in logins)
