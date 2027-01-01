# Parquet encryption

!!! warning "Unstable"

    Parquet encryption support is considered unstable. It may be changed at any point without it
    being considered a breaking change.

Polars supports reading and writing Parquet files that use
[Parquet Modular Encryption](https://parquet.apache.org/docs/file-format/data-pages/encryption/).
This allows encrypting different parts of Parquet files with different encryption keys for
fine-grained control over access to data.

Encryption is supported via the `encryption` parameter on
[`write_parquet`](https://docs.polars.io/api/python/stable/reference/api/polars.DataFrame.write_parquet.html)
and
[`sink_parquet`](https://docs.polars.io/api/python/stable/reference/api/polars.LazyFrame.sink_parquet.html),
and decryption is via the `decryption` parameter on
[`read_parquet`](https://docs.polars.io/api/python/stable/reference/api/polars.read_parquet.html)
and
[`scan_parquet`](https://docs.polars.io/api/python/stable/reference/api/polars.scan_parquet.html).

## Direct encryption keys

The simplest way to work with encrypted Parquet files is to directly specify 16 or 32-byte (AES-128
or AES-256) encryption keys, using
[`ParquetEncryptionProperties`](https://docs.polars.io/api/python/stable/reference/api/polars.ParquetEncryptionProperties.html)
when writing, and
[`ParquetDecryptionProperties`](https://docs.polars.io/api/python/stable/reference/api/polars.ParquetDecryptionProperties.html)
when reading.

For example, you can write a Parquet file that uses different encryption keys for different columns:

{{code_block('user-guide/io/parquet/encryption','direct_write',['ParquetEncryptionProperties','write_parquet'])}}

```python exec="on" session="user-guide/io/parquet/encryption"
--8<-- "python/user-guide/io/parquet/encryption.py:direct_write"
```

If `column_keys` is omitted, all columns are encrypted with `footer_key`. If `column_keys` is
provided, only the listed columns are encrypted and any other columns are written unencrypted. You
can also pass `plaintext_footer=True` to allow readers without keys to inspect the schema or read
unencrypted columns. When a plaintext footer is used, the footer is still signed with `footer_key`
so readers with `footer_key` can detect tampering.

When reading this file, you only need to provide decryption keys for the footer and the columns that
are read:

{{code_block('user-guide/io/parquet/encryption','direct_read',['ParquetDecryptionProperties','scan_parquet'])}}

```python exec="on" result="text" session="user-guide/io/parquet/encryption"
--8<-- "python/user-guide/io/parquet/encryption.py:direct_read"
```

!!! warning "Query serialization"

    When a `LazyFrame` using `ParquetEncryptionProperties` or `ParquetDecryptionProperties` is
    serialized (when running a query remotely for example), the keys are stored unencrypted in the
    serialized query plan. To avoid serializing encryption keys, use a KMS instead.

## Using a Key Management Service (KMS)

Rather than directly managing encryption keys, it's often preferable to use a key management service
(KMS) to store master keys, and encrypt Parquet files using envelope encryption, where new random
keys are generated for each file and then encrypted using the KMS. This avoids having to provide
direct access to secure encryption keys, reduces key reuse, and avoids embedding raw keys in
serialized queries.

To write and read Parquet files with a KMS, you first need to implement a
[`KmsClient`](https://docs.polars.io/api/python/stable/reference/api/polars.io.parquet.encryption.KmsClient.html)
class that lets Polars interact with your KMS to wrap (encrypt) and unwrap (decrypt) keys:

{{code_block('user-guide/io/parquet/encryption','kms_client',['KmsClient','KmsConnectionConfig'])}}

```python exec="on" session="user-guide/io/parquet/encryption"
--8<-- "python/user-guide/io/parquet/encryption.py:kms_client"
--8<-- "python/user-guide/io/parquet/encryption.py:kms_client_impl"
```

Polars is also compatible with KMS clients that derive from PyArrow's base `KmsClient` class,
allowing you to easily reuse KMS client classes between libraries. Because `wrap_key` and
`unwrap_key` may be called concurrently from multiple threads, these methods must be thread-safe.

A `KmsClient` factory is used to create a
[`CryptoFactory`](https://docs.polars.io/api/python/stable/reference/api/polars.io.parquet.encryption.CryptoFactory.html),
which manages `KmsClient` instances and internal key caches. Reuse a single `CryptoFactory` across
queries to take advantage of its caching and avoid redundant KMS calls.

When writing an encrypted Parquet file, you configure the master encryption keys with an
[`EncryptionConfiguration`](https://docs.polars.io/api/python/stable/reference/api/polars.io.parquet.encryption.EncryptionConfiguration.html)
and specify how to connect to the KMS with a
[`KmsConnectionConfig`](https://docs.polars.io/api/python/stable/reference/api/polars.io.parquet.encryption.KmsConnectionConfig.html),
then combine them with a `CryptoFactory` to define a
[`ParquetEncryptionConfig`](https://docs.polars.io/api/python/stable/reference/api/polars.io.parquet.encryption.ParquetEncryptionConfig.html):

{{code_block('user-guide/io/parquet/encryption','kms_write',['CryptoFactory','KmsConnectionConfig','EncryptionConfiguration','ParquetEncryptionConfig','write_parquet'])}}

```python exec="on" session="user-guide/io/parquet/encryption"
--8<-- "python/user-guide/io/parquet/encryption.py:kms_write"
```

Note that `EncryptionConfiguration.column_keys` maps master key IDs to lists of column names (unlike
`ParquetEncryptionProperties`, which maps column names to raw keys). To encrypt all columns with
`footer_key` instead, pass `uniform_encryption=True` rather than `column_keys`. As with direct keys,
`plaintext_footer=True` is also supported.

When reading back this Parquet file, the file's internal metadata tells Polars which master keys are
required to read the footer and column data, so these do not need to be specified when creating a
[`ParquetDecryptionConfig`](https://docs.polars.io/api/python/stable/reference/api/polars.io.parquet.encryption.ParquetDecryptionConfig.html)
and
[`DecryptionConfiguration`](https://docs.polars.io/api/python/stable/reference/api/polars.io.parquet.encryption.DecryptionConfiguration.html):

{{code_block('user-guide/io/parquet/encryption','kms_read',['ParquetDecryptionConfig','DecryptionConfiguration','scan_parquet'])}}

```python exec="on" result="text" session="user-guide/io/parquet/encryption"
--8<-- "python/user-guide/io/parquet/encryption.py:kms_read"
```

If you serialize queries for remote execution, it's recommended that you configure your `KmsClient`
to obtain credentials from its runtime environment rather than via
`KmsConnectionConfig.key_access_token`, since the token is included in the serialized query and
cannot be refreshed remotely.

See the
[Parquet encryption API reference](https://docs.polars.io/api/python/stable/reference/io.html#parquet-encryption)
for additional options such as AAD prefixes, double-wrapping, and cache lifetimes.
