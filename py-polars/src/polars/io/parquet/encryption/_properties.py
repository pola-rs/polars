from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any

from polars._utils.various import qualified_type_name

with contextlib.suppress(ImportError):  # Module not available when building docs
    from polars._plr import PyParquetDecryption, PyParquetEncryption

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class ParquetEncryptionProperties:
    """
    Properties for writing Parquet files encrypted with Parquet modular encryption.

    .. warning::
        This functionality is considered **unstable**. It may be changed
        at any point without it being considered a breaking change.

    Parameters
    ----------
    footer_key
        The key used to encrypt the file footer, or to sign the footer if
        `plaintext_footer` is set. If no column keys are specified, all columns
        are also encrypted with the footer key.
    column_keys
        Keys used to encrypt columns with column-specific keys, keyed by column
        name. If any column keys are specified, only the columns with a key are
        encrypted and all other columns are written unencrypted. For nested
        columns, the column name is the dot-separated path in the Parquet schema,
        e.g. `a.b.c`.
    plaintext_footer
        Write the file footer in plaintext rather than encrypting it, so that
        readers without the footer key can read the schema and any unencrypted
        columns. The footer is still signed with the footer key.
    aad_prefix
        The AAD (additional authenticated data) prefix. Readers that provide an
        AAD prefix can only read files written with the same prefix, which
        protects against a file being swapped for one written with a different
        prefix, such as an older version of the file. The same prefix is used for
        every file written by a single `write_parquet` or `sink_parquet` call, so
        it does not protect against swapping files written together when
        partitioning, or files from different calls that used the same prefix.
    store_aad_prefix
        Store the AAD prefix in the file. If this is false, readers must provide
        the AAD prefix in order to read the file.

    Notes
    -----
    The keys are stored unencrypted in the serialized query when a query that uses
    these properties is serialized, for example with :meth:`LazyFrame.serialize`,
    by pickling a LazyFrame, or to run on Polars Nanook. Anyone who can read the
    serialized query can decrypt the files with these keys, so treat it as being as
    sensitive as the keys themselves. To avoid serializing keys, use
    :class:`ParquetEncryptionConfig` and :class:`ParquetDecryptionConfig` with a
    Key Management Service instead. These never serialize encryption keys, but do
    serialize the KMS key access token (see :class:`KmsConnectionConfig`).

    Examples
    --------
    >>> encryption_properties = pl.ParquetEncryptionProperties(
    ...     footer_key=b"0123456789012345",
    ...     column_keys={"x": b"1234567890123450"},
    ... )
    """

    def __init__(
        self,
        *,
        footer_key: bytes,
        column_keys: Mapping[str, bytes] | None = None,
        plaintext_footer: bool = False,
        aad_prefix: bytes | None = None,
        store_aad_prefix: bool = False,
    ) -> None:
        _check_bytes(footer_key, "footer_key")
        column_keys_list = list(column_keys.items()) if column_keys is not None else []
        for column_name, key in column_keys_list:
            _check_bytes(key, f"key for column {column_name!r}")
        if aad_prefix is not None:
            _check_bytes(aad_prefix, "aad_prefix")
        elif store_aad_prefix:
            msg = "store_aad_prefix requires aad_prefix to be set"
            raise ValueError(msg)

        self._pyencryption = PyParquetEncryption.from_keys(
            footer_key,
            column_keys_list,
            plaintext_footer,
            aad_prefix,
            store_aad_prefix,
        )


class ParquetDecryptionProperties:
    """
    Properties for reading Parquet files encrypted with Parquet modular encryption.

    .. warning::
        This functionality is considered **unstable**. It may be changed
        at any point without it being considered a breaking change.

    Parameters
    ----------
    footer_key
        The key used to decrypt the file footer. This is also used to decrypt
        column data for files where all columns are encrypted with the footer key.
    column_keys
        Keys used to decrypt columns that are encrypted with column-specific keys,
        keyed by column name. For nested columns, the column name is the
        dot-separated path in the Parquet schema, e.g. `a.b.c`.
    aad_prefix
        The AAD (additional authenticated data) prefix. This must be provided if
        the file was written with an AAD prefix that is not stored in the file.
    verify_footer_signature
        Verify the footer signature of encrypted files with a plaintext footer.

    Notes
    -----
    The keys are stored unencrypted in the serialized query when a query that uses
    these properties is serialized, for example with :meth:`LazyFrame.serialize`,
    by pickling a LazyFrame, or to run on Polars Nanook. Anyone who can read the
    serialized query can decrypt the files with these keys, so treat it as being as
    sensitive as the keys themselves. To avoid serializing keys, use
    :class:`ParquetEncryptionConfig` and :class:`ParquetDecryptionConfig` with a
    Key Management Service instead. These never serialize encryption keys, but do
    serialize the KMS key access token (see :class:`KmsConnectionConfig`).

    Examples
    --------
    >>> decryption_properties = pl.ParquetDecryptionProperties(
    ...     footer_key=b"0123456789012345",
    ...     column_keys={"x": b"1234567890123450"},
    ... )
    """

    def __init__(
        self,
        *,
        footer_key: bytes,
        column_keys: Mapping[str, bytes] | None = None,
        aad_prefix: bytes | None = None,
        verify_footer_signature: bool = True,
    ) -> None:
        _check_bytes(footer_key, "footer_key")
        column_keys_list = list(column_keys.items()) if column_keys is not None else []
        for column_name, key in column_keys_list:
            _check_bytes(key, f"key for column {column_name!r}")
        if aad_prefix is not None:
            _check_bytes(aad_prefix, "aad_prefix")

        self._pydecryption = PyParquetDecryption.from_keys(
            footer_key,
            column_keys_list,
            aad_prefix,
            verify_footer_signature,
        )

    @classmethod
    def _from_iceberg_keys(
        cls,
        parquet: Sequence[tuple[str, bytes, bytes | None]],
        puffin: Mapping[str, bytes],
    ) -> ParquetDecryptionProperties:
        properties = cls.__new__(cls)
        properties._pydecryption = PyParquetDecryption.from_iceberg_keys(
            parquet, list(puffin.items())
        )
        return properties


def _check_bytes(value: Any, name: str) -> None:
    if not isinstance(value, bytes):
        msg = f"{name} must be bytes, got {qualified_type_name(value)!r}"
        raise TypeError(msg)
