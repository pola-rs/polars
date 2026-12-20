# --8<-- [start:direct_write]
import polars as pl

encryption_properties = pl.ParquetEncryptionProperties(
    footer_key=b"0123456789012345",
    column_keys={"foo": b"1234567890123450", "bar": b"1234567890123451"},
)

df = pl.DataFrame({"foo": [1, 2, 3], "bar": [None, "bak", "baz"]})
df.write_parquet(
    "docs/assets/data/encrypted.parquet",
    encryption=encryption_properties,
)
# --8<-- [end:direct_write]

# --8<-- [start:direct_read]
decryption_properties = pl.ParquetDecryptionProperties(
    footer_key=b"0123456789012345",
    column_keys={"bar": b"1234567890123451"},
)

df_subset = (
    pl.scan_parquet(
        "docs/assets/data/encrypted.parquet",
        decryption=decryption_properties,
    )
    .select(pl.col("bar"))
    .collect()
)
print(df_subset)
# --8<-- [end:direct_read]

# KMS client implementation with methods elided, for display in the docs:
# --8<-- [start:kms_client]
from polars.io.parquet.encryption import KmsClient, KmsConnectionConfig


class MyKmsClient(KmsClient):
    def __init__(self, kms_connection_config: KmsConnectionConfig) -> None:
        # Initialize a client for your KMS using kms_connection_config.kms_instance_url,
        # kms_connection_config.key_access_token, etc.
        ...

    def wrap_key(self, key_bytes: bytes, master_key_identifier: str) -> str:
        # Encrypt key_bytes with the master key identified by master_key_identifier
        # and return the wrapped key as a string (for example, base64-encoded).
        ...

    def unwrap_key(self, wrapped_key: str, master_key_identifier: str) -> bytes:
        # Decrypt wrapped_key with the master key identified by master_key_identifier
        # and return the raw key bytes.
        ...


# --8<-- [end:kms_client]

# Dummy KMS client implementation that can be used for later examples:
# --8<-- [start:kms_client_impl]
import base64

_MASTER_KEYS = {
    "footer_key_id": b"0123456789012345",
    "foo_key_id": b"1234567890123450",
    "bar_key_id": b"1234567890123451",
}


class MyKmsClient(KmsClient):
    def __init__(self, kms_connection_config: KmsConnectionConfig) -> None:
        self.kms_instance_url = kms_connection_config.kms_instance_url

    def wrap_key(self, key_bytes: bytes, master_key_identifier: str) -> str:
        master_key = _MASTER_KEYS[master_key_identifier]
        wrapped = bytes(
            b ^ master_key[i % len(master_key)] for i, b in enumerate(key_bytes)
        )
        return base64.b64encode(wrapped).decode()

    def unwrap_key(self, wrapped_key: str, master_key_identifier: str) -> bytes:
        master_key = _MASTER_KEYS[master_key_identifier]
        raw = base64.b64decode(wrapped_key)
        return bytes(b ^ master_key[i % len(master_key)] for i, b in enumerate(raw))


# --8<-- [end:kms_client_impl]

# --8<-- [start:kms_write]
from polars.io.parquet.encryption import (
    CryptoFactory,
    EncryptionConfiguration,
    KmsConnectionConfig,
    ParquetEncryptionConfig,
)

crypto_factory = CryptoFactory(MyKmsClient)
kms_connection_config = KmsConnectionConfig(
    kms_instance_url="https://kms.example.com",
)
encryption_configuration = EncryptionConfiguration(
    footer_key="footer_key_id",
    column_keys={"foo_key_id": ["foo"], "bar_key_id": ["bar"]},
)
encryption = ParquetEncryptionConfig(
    crypto_factory,
    kms_connection_config,
    encryption_configuration,
)

df.write_parquet("docs/assets/data/encrypted_kms.parquet", encryption=encryption)
# --8<-- [end:kms_write]

# --8<-- [start:kms_read]
from polars.io.parquet.encryption import (
    DecryptionConfiguration,
    ParquetDecryptionConfig,
)

decryption = ParquetDecryptionConfig(
    crypto_factory,
    kms_connection_config,
    DecryptionConfiguration(),
)

df_subset = (
    pl.scan_parquet(
        "docs/assets/data/encrypted_kms.parquet",
        decryption=decryption,
    )
    .select(pl.col("bar"))
    .collect()
)
print(df_subset)
# --8<-- [end:kms_read]
