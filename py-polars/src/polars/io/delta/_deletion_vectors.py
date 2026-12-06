from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from polars.exceptions import ComputeError

if TYPE_CHECKING:
    from polars._typing import DeletionFiles

_Z85 = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.-:+=^!/*?&<>()[]{}@%$#"


def _decode_z85(value: str) -> bytes:
    if len(value) % 5:
        msg = "invalid Delta deletion vector Z85 length"
        raise ComputeError(msg)
    out = bytearray()
    try:
        for offset in range(0, len(value), 5):
            n = 0
            for c in value[offset : offset + 5]:
                n = n * 85 + _Z85.index(c)
            out.extend(n.to_bytes(4, "big"))
    except (ValueError, OverflowError) as e:
        msg = "invalid Delta deletion vector Z85 encoding"
        raise ComputeError(msg) from e
    return bytes(out)


def _normalize_path(path: str) -> str:
    path = path.removeprefix("file://").replace("lakefs://", "s3://", 1)
    if len(path) > 2 and path[0] == "/" and path[2] == ":" and path[1].isalpha():
        path = path[1:]
    return path


def _data_file_candidates(path: str) -> tuple[str, ...]:
    """The forms of an add action's `path` that `file_uris()` may show for it."""
    from urllib.parse import quote, unquote

    from polars.io.delta._dataset import _URL_PATH_SAFE

    return (
        path,
        unquote(path),
        unquote(_normalize_path(path)),
        # delta-rs re-escapes what its URL join escapes (space), keeps the rest (`%25`).
        quote(unquote(path), safe=_URL_PATH_SAFE),
    )


def _native_deletion_vectors(
    add_actions: pl.DataFrame, paths: list[str], table_root: str
) -> DeletionFiles | None:
    """Use descriptor-capable delta-rs; None requests the older callback fallback."""
    if "deletion_vector" not in add_actions:
        return None
    # Other fields are ignored, and the integer widths may differ (delta-rs versions).
    expected = {
        "storageType": pl.String,
        "pathOrInlineDv": pl.String,
        "offset": pl.Int32,
        "sizeInBytes": pl.Int32,
        "cardinality": pl.Int64,
    }
    dtype = add_actions.schema["deletion_vector"]
    if not isinstance(dtype, pl.Struct) or not expected.keys() <= {
        f.name for f in dtype.fields
    }:
        msg = f"invalid Delta deletion_vector descriptor schema: {dtype}"
        raise ComputeError(msg)
    try:
        descriptors = (
            add_actions["deletion_vector"]
            .struct.unnest()
            .select(pl.col(name).cast(dt, strict=True) for name, dt in expected.items())
        )
    except pl.exceptions.PolarsError as e:
        msg = f"invalid Delta deletion_vector descriptor: {e}"
        raise ComputeError(msg) from e
    has_descriptor = add_actions["deletion_vector"].is_not_null()

    from urllib.parse import unquote, urlsplit
    from uuid import UUID

    if "://" not in table_root:
        # `_table_root` keeps the escapes of a local `table_uri`, file_uris() decodes.
        table_root = unquote(table_root)

    storage_root = unquote(table_root) if "://" in table_root else table_root

    # `file_uris()` lists the add actions in order: pair them by position.
    if len(paths) != add_actions.height:
        msg = "delta add actions are not in file_uris() order"
        raise ComputeError(msg)

    out: dict[int, tuple[str | bytes, int, int, int]] = {}
    for index, (path, uri, is_dv, dv) in enumerate(
        zip(
            add_actions["path"],
            paths,
            has_descriptor,
            descriptors.iter_rows(named=True),
            strict=True,
        )
    ):
        if not is_dv:
            continue
        # file_uris() unescapes local paths and keeps the log's escapes for cloud ones.
        # A candidate is the whole URI or its trailing path segments, not `xa.parquet`.
        if not any(
            uri == candidate or uri.endswith("/" + candidate)
            for candidate in _data_file_candidates(path)
        ):
            msg = f"cannot match Delta deletion vector data file: {path}"
            raise ComputeError(msg)
        storage, location = dv["storageType"], dv["pathOrInlineDv"]
        size, cardinality, offset = dv["sizeInBytes"], dv["cardinality"], dv["offset"]
        if (
            storage not in ("i", "u", "p")
            or not isinstance(location, str)
            or size is None
            or size < 0
            or cardinality is None
            or cardinality < 0
            or (offset is not None and offset < 0)
        ):
            msg = "invalid Delta deletion vector descriptor"
            raise ComputeError(msg)
        if storage == "i":
            if offset is not None:
                msg = "inline Delta deletion vector must not have an offset"
                raise ComputeError(msg)
            decoded = _decode_z85(location)
            if len(decoded) < size or len(decoded) - size > 3 or any(decoded[size:]):
                msg = "inline Delta deletion vector size mismatch"
                raise ComputeError(msg)
            value: str | bytes = decoded[:size]
        elif storage == "u":
            if len(location) < 20:
                msg = "invalid Delta deletion vector UUID"
                raise ComputeError(msg)
            prefix, encoded = location[:-20], location[-20:]
            decoded_prefix = unquote(prefix)
            # Prefix is a table-relative directory, never an absolute path/URL.
            if (
                decoded_prefix.startswith("/")
                or ".." in decoded_prefix.split("/")
                or urlsplit(decoded_prefix).scheme
            ):
                msg = "invalid Delta deletion vector path prefix"
                raise ComputeError(msg)
            value = (
                storage_root
                + (decoded_prefix + "/" if decoded_prefix else "")
                + f"deletion_vector_{UUID(bytes=_decode_z85(encoded))}.bin"
            )
        else:
            parts = urlsplit(location)
            if not parts.scheme and not location.startswith("/"):
                msg = "Delta deletion vector p path must be absolute"
                raise ComputeError(msg)
            # The only gate on signed URLs, on the raw path: any `?`, even an empty
            # query. A `%3F` is part of the path.
            if parts.scheme in ("http", "https") and "?" in location:
                msg = (
                    "Delta deletion vector URLs with a query string "
                    "(signed URLs) are not supported"
                )
                raise ComputeError(msg)
            value = unquote(_normalize_path(location))
        out[index] = (value, offset or 0, size, cardinality)
    return "delta-deletion-vector-native", out
