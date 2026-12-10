from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pyarrow.parquet as pq
import pyarrow.parquet.encryption as pe
import pytest
from pyiceberg.schema import Schema
from pyiceberg.table import StaticTable, Table
from pyiceberg.types import LongType, NestedField

import polars as pl
from polars.testing import assert_frame_equal
from tests.unit.io.test_iceberg import (
    new_iceberg_table,
    sqlcatalog_uses_null_pool_connections,  # noqa: F401
)

if TYPE_CHECKING:
    from pathlib import Path

    from pyiceberg.encryption.kms import KeyManagementClient

    from polars._typing import EngineType


@pytest.fixture
def identity_kms() -> KeyManagementClient:
    pytest.importorskip("pyiceberg.encryption.kms")
    from pyiceberg.encryption.kms import KeyManagementClient

    class IdentityKms(KeyManagementClient):  # type: ignore[misc]
        def wrap_key(self, key: bytes, wrapping_key_id: str) -> bytes:
            return key

        def unwrap_key(self, wrapped_key: bytes, wrapping_key_id: str) -> bytes:
            if wrapping_key_id not in {"test-master", "old", "new"}:
                msg = f"access denied for {wrapping_key_id}"
                raise PermissionError(msg)
            return wrapped_key

    return IdentityKms()


@pytest.mark.parametrize("engine", ["streaming", "in-memory"])
@pytest.mark.parametrize("uri", [False, True])
@pytest.mark.write_disk
def test_different_file_keys_and_encrypted_position_deletes(
    tmp_path: Path, engine: EngineType, uri: bool
) -> None:
    paths = []
    keys = []
    for i in range(2):
        path = tmp_path / f"data-{i}.parquet"
        key, aad = bytes([i + 1]) * 16, bytes([i + 2]) * 16
        pq.write_table(
            pl.DataFrame({"x": list(range(i * 3, i * 3 + 3))}).to_arrow(),
            path,
            encryption_properties=pe.create_encryption_properties(
                key, aad_prefix=aad, store_aad_prefix=False
            ),
        )
        source = path.as_uri() if uri else str(path)
        paths.append(source)
        keys.append((source, key, aad))
    delete_sources = {}
    for i, source in enumerate(paths):
        delete_path = tmp_path / f"deletes-{i}.parquet"
        delete_source = delete_path.as_uri() if uri else str(delete_path)
        key, aad = bytes([i + 10]) * 16, b"delete"
        pq.write_table(
            pl.DataFrame({"file_path": [source], "pos": [1 - i]}).to_arrow(),
            delete_path,
            encryption_properties=pe.create_encryption_properties(
                key, aad_prefix=aad, store_aad_prefix=False
            ),
        )
        keys.append((delete_source, key, aad))
        delete_sources[i] = [delete_source]
    q = pl.scan_parquet(
        paths,
        decryption=pl.ParquetDecryptionProperties._from_iceberg_keys(keys, {}),
        _deletion_files=("iceberg", (delete_sources, {})),
    )
    expected = pl.DataFrame({"x": [0, 2, 4, 5]})
    assert_frame_equal(q.collect(engine=engine), expected)
    assert_frame_equal(q.tail(2).collect(engine=engine), expected.tail(2))
    assert_frame_equal(
        q.filter(pl.col("x") >= 2).collect(engine=engine),
        expected.filter(pl.col("x") >= 2),
    )
    assert q.select(pl.len()).collect(engine=engine).item() == 4
    with pytest.raises(
        pl.exceptions.ComputeError, match="containing Iceberg file keys"
    ):
        q.serialize()
    keys[1] = (paths[1], keys[0][1], keys[0][2])
    with pytest.raises(pl.exceptions.ComputeError):
        pl.scan_parquet(
            paths,
            decryption=pl.ParquetDecryptionProperties._from_iceberg_keys(keys, {}),
        ).collect(engine=engine)


@pytest.mark.parametrize("engine", ["streaming", "in-memory"])
@pytest.mark.parametrize("deletes", ["positions", "vectors"])
@pytest.mark.parametrize("use_table", [False, True])
def test_java_encrypted_table(
    io_files_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    identity_kms: KeyManagementClient,
    deletes: str,
    engine: EngineType,
    use_table: bool,
) -> None:
    fixtures = io_files_path / "iceberg-encrypted"
    monkeypatch.chdir(fixtures)
    path = str(fixtures / f"{deletes}.metadata.json")
    if use_table:
        source = StaticTable.from_metadata(path)
        table = Table(  # type: ignore[call-arg]
            identifier=source.name(),
            metadata=source.metadata,
            metadata_location=source.metadata_location,
            io=source.io,
            catalog=source.catalog,
            kms_client=identity_kms,
        )
        scan = pl.scan_iceberg(table)
    else:
        scan = pl.scan_iceberg(path, kms_client=identity_kms)

    with pytest.raises(pl.exceptions.ComputeError, match="cannot serialize"):
        scan.serialize()
    expected = pl.DataFrame({"x": [0, 2]})
    assert_frame_equal(scan.collect(engine=engine), expected)
    assert_frame_equal(scan.tail(1).collect(engine=engine), expected.tail(1))
    assert_frame_equal(
        scan.filter(pl.col("x") == 0).collect(engine=engine), expected.head(1)
    )
    assert scan.select(pl.len()).collect(engine=engine).item() == 2
    with pytest.raises(pl.exceptions.ComputeError, match="cannot serialize"):
        scan.serialize()


def test_java_encrypted_vector_without_content_offset(
    io_files_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    identity_kms: KeyManagementClient,
) -> None:
    from pyiceberg.manifest import DataFile

    fixtures = io_files_path / "iceberg-encrypted"
    monkeypatch.chdir(fixtures)
    monkeypatch.setattr(DataFile, "content_offset", property(lambda self: None))
    scan = pl.scan_iceberg(
        str(fixtures / "vectors.metadata.json"), kms_client=identity_kms
    )
    assert_frame_equal(scan.collect(), pl.DataFrame({"x": [0, 2]}))


def test_encrypted_table_requires_client_or_upgrade(io_files_path: Path) -> None:
    path = io_files_path / "iceberg-encrypted" / "positions.metadata.json"
    if hasattr(Table, "encryption_manager"):
        with pytest.raises(ValueError, match="no key management client"):
            pl.scan_iceberg(str(path)).collect()
    else:
        with pytest.raises(
            pl.exceptions.ModuleUpgradeRequiredError,
            match=r"PyIceberg.*encryption support",
        ):
            pl.scan_iceberg(str(path)).collect()


@pytest.mark.write_disk
def test_plaintext_table_with_catalog_kms(tmp_path: Path) -> None:
    table, _ = new_iceberg_table(
        tmp_path, schema=Schema(NestedField(1, "x", LongType()))
    )
    expected = pl.DataFrame({"x": [10, 20]})
    table.append(expected.to_arrow())
    table.catalog.properties["py-kms-impl"] = "unused.Client"
    assert_frame_equal(
        pl.scan_iceberg(table, reader_override="pyiceberg").collect(), expected
    )


@pytest.mark.parametrize("engine", ["streaming", "in-memory"])
@pytest.mark.write_disk
def test_incremental_key_rotation(
    tmp_path: Path, identity_kms: KeyManagementClient, engine: EngineType
) -> None:
    from pyiceberg.encryption.io import EncryptedOutputFile
    from pyiceberg.encryption.manager import EncryptionManager

    table, _ = new_iceberg_table(
        tmp_path, schema=Schema(NestedField(1, "x", LongType()))
    )
    for i in range(4):
        table.append(pl.DataFrame({"x": [i]}).to_arrow())
    with table.io.new_input(table.metadata_location).open() as stream:
        metadata: dict[str, Any] = json.load(stream)
    snapshots = metadata["snapshots"]
    ids = [s["snapshot-id"] for s in snapshots]
    metadata["format-version"] = 3
    metadata["next-row-id"] = 4
    metadata["properties"]["encryption.key-id"] = "denied"
    metadata["encryption-keys"] = []
    for snapshot, master in zip(snapshots[1:], ["old", "new", "denied"], strict=True):
        manager = EncryptionManager(identity_kms, master)
        manifest_list = str(tmp_path / f"{master}-list.avro")
        encrypted = EncryptedOutputFile(
            table.io.new_output(manifest_list), manager.generate_key_metadata()
        )
        with (
            table.io.new_input(snapshot["manifest-list"]).open() as src,
            encrypted.create() as dst,
        ):
            dst.write(src.read())
        snapshot["manifest-list"] = manifest_list
        snapshot["key-id"] = manager.encrypt_manifest_list_key_metadata(
            encrypted.key_metadata
        )
        metadata["encryption-keys"].extend(
            key.model_dump(mode="json", by_alias=True)
            for key in manager.encryption_keys
        )
    path = tmp_path / "rotated.metadata.json"
    path.write_text(json.dumps(metadata), encoding="utf-8")

    scan = pl.scan_iceberg(
        str(path),
        kms_client=identity_kms,
        from_snapshot_id_exclusive=ids[0],
        to_snapshot_id_inclusive=ids[2],
    )
    assert_frame_equal(
        scan.sort("x").collect(engine=engine), pl.DataFrame({"x": [1, 2]})
    )
    assert (
        scan.filter(pl.col("x") == 2).select(pl.len()).collect(engine=engine).item()
        == 1
    )
    scan = pl.scan_iceberg(
        str(path), kms_client=identity_kms, to_snapshot_id_inclusive=ids[2]
    )
    assert_frame_equal(
        scan.sort("x").collect(engine=engine), pl.DataFrame({"x": [0, 1, 2]})
    )
    with pytest.raises(PermissionError, match="access denied for denied"):
        pl.scan_iceberg(str(path), kms_client=identity_kms).collect(engine=engine)


def test_aws_kms_client(io_files_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("pyiceberg.encryption.aws_kms")
    from botocore.stub import Stubber
    from pyiceberg.encryption.aws_kms import AwsKeyManagementClient

    monkeypatch.chdir(io_files_path / "iceberg-encrypted")
    path = "positions.metadata.json"
    table = StaticTable.from_metadata(path)
    assert hasattr(table.metadata, "encryption_keys")
    kek = next(
        k for k in table.metadata.encryption_keys if k.encrypted_by_id == "test-master"
    )
    client = AwsKeyManagementClient(
        {
            "client.region": "us-east-1",
            "client.access-key-id": "test",
            "client.secret-access-key": "test",
        }
    )
    with Stubber(client._client) as stub:
        stub.add_response(
            "decrypt",
            {"Plaintext": kek.encrypted_key_metadata},
            {"KeyId": "test-master", "CiphertextBlob": kek.encrypted_key_metadata},
        )
        assert_frame_equal(
            pl.scan_iceberg(table, kms_client=client).collect(),
            pl.DataFrame({"x": [0, 2]}),
        )
        stub.assert_no_pending_responses()
