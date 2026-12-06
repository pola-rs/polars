from __future__ import annotations

import struct
import zlib
from typing import TYPE_CHECKING

import pytest

import polars as pl
from polars.exceptions import ComputeError
from polars.io.delta._deletion_vectors import (
    _data_file_candidates,
    _decode_z85,
    _native_deletion_vectors,
)
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from pathlib import Path

    from polars._typing import DeletionFiles


def actions(dv: dict[str, object] | None) -> pl.DataFrame:
    return pl.DataFrame(
        {"path": ["a%20b.parquet"], "deletion_vector": [dv]},
        schema={
            "path": pl.String,
            "deletion_vector": pl.Struct(
                {
                    "storageType": pl.String,
                    "pathOrInlineDv": pl.String,
                    "offset": pl.Int32,
                    "sizeInBytes": pl.Int32,
                    "cardinality": pl.Int64,
                }
            ),
        },
    )


def test_native_descriptor_capability_and_validation() -> None:
    paths = ["/table/a b.parquet"]
    assert _native_deletion_vectors(pl.DataFrame(), paths, "/table/") is None
    assert _native_deletion_vectors(actions(None), paths, "/table/") == (
        "delta-deletion-vector-native",
        {},
    )
    dv: dict[str, object] = {
        "storageType": "u",
        "pathOrInlineDv": "ab^-aqEH.-t@S}K{vb[*k^",
        "offset": 4,
        "sizeInBytes": 40,
        "cardinality": 6,
    }
    result = _native_deletion_vectors(actions(dv), paths, "/table/")
    assert result == (
        "delta-deletion-vector-native",
        {
            0: (
                "/table/ab/deletion_vector_d2c639aa-8816-431a-aaf6-d3fe2512ff61.bin",
                4,
                40,
                6,
            )
        },
    )
    with pytest.raises(ComputeError, match="schema"):
        _native_deletion_vectors(
            pl.DataFrame({"deletion_vector": [1]}), paths, "/table/"
        )
    with pytest.raises(ComputeError, match="absolute"):
        _native_deletion_vectors(
            actions({**dv, "storageType": "p", "pathOrInlineDv": "relative"}),
            paths,
            "/table/",
        )
    with pytest.raises(ComputeError, match="Z85"):
        _decode_z85("#####")


@pytest.mark.parametrize("storage", ["u", "p"])
@pytest.mark.parametrize("offset", [None, 0, 1])
def test_native_persisted_descriptor_offset(storage: str, offset: int | None) -> None:
    location = "^-aqEH.-t@S}K{vb[*k^" if storage == "u" else "/table/dv.bin"
    result = _native_deletion_vectors(
        actions(
            {
                "storageType": storage,
                "pathOrInlineDv": location,
                "offset": offset,
                "sizeInBytes": 44,
                "cardinality": 6,
            }
        ),
        ["/table/a b.parquet"],
        "/table/",
    )
    assert result is not None
    # PROTOCOL and Spark default an absent persisted offset to zero.
    assert isinstance(result[1], dict)
    assert result[1][0][1] == (0 if offset is None else offset)


def test_native_inline_descriptor() -> None:
    literal = "^Bg9^0rr910000000000iXQKl0rr91000f55c8Xg0@@D72lkbi5=-{L"
    result = _native_deletion_vectors(
        actions(
            {
                "storageType": "i",
                "pathOrInlineDv": literal,
                "offset": None,
                "sizeInBytes": 44,
                "cardinality": 6,
            }
        ),
        ["/table/a b.parquet"],
        "/table/",
    )
    assert result == (
        "delta-deletion-vector-native",
        {0: (_decode_z85(literal), 0, 44, 6)},
    )


@pytest.mark.parametrize(
    ("data_path", "dv_path", "expected"),
    [
        ("file:///table/a%20b.parquet", "file:///table/dv%20x.bin", "/table/dv x.bin"),
        (
            "file:///table/a%20b.parquet",
            "file:///table/dv%2520x.bin",
            "/table/dv%20x.bin",
        ),
        (
            "file:///table/a%20b.parquet",
            "file:///elsewhere/dv%20x.bin",
            "/elsewhere/dv x.bin",
        ),
    ],
)
def test_native_absolute_local_uri_paths(
    data_path: str, dv_path: str, expected: str
) -> None:
    add_actions = actions(
        {
            "storageType": "p",
            "pathOrInlineDv": dv_path,
            "offset": 1,
            "sizeInBytes": 44,
            "cardinality": 6,
        }
    )
    add_actions = add_actions.with_columns(pl.lit(data_path).alias("path"))
    assert _native_deletion_vectors(add_actions, ["/table/a b.parquet"], "/table/") == (
        "delta-deletion-vector-native",
        {0: (expected, 1, 44, 6)},
    )


@pytest.mark.parametrize("root", ["/table/", "s3://bucket/table/"])
def test_native_relative_uuid_prefix_decodes_once(root: str) -> None:
    add_actions = actions(
        {
            "storageType": "u",
            "pathOrInlineDv": "a%2520b^-aqEH.-t@S}K{vb[*k^",
            "offset": 1,
            "sizeInBytes": 44,
            "cardinality": 6,
        }
    )
    data_path = root + ("a%20b.parquet" if root.startswith("s3:") else "a b.parquet")
    assert _native_deletion_vectors(add_actions, [data_path], root) == (
        "delta-deletion-vector-native",
        {
            0: (
                root + "a%20b/deletion_vector_d2c639aa-8816-431a-aaf6-d3fe2512ff61.bin",
                1,
                44,
                6,
            )
        },
    )


@pytest.mark.parametrize(
    ("storage", "location", "key"),
    [
        (
            "u",
            "space%20prefix^-aqEH.-t@S}K{vb[*k^",
            "space prefix/deletion_vector_d2c639aa-8816-431a-aaf6-d3fe2512ff61.bin",
        ),
        ("p", "s3://bucket/table%20root/dv%20x%2520y.bin", "dv x%20y.bin"),
    ],
)
def test_native_descriptor_uses_raw_cloud_key(
    storage: str, location: str, key: str
) -> None:
    root = "s3://bucket/table%20root/"
    add_actions = actions(
        {
            "storageType": storage,
            "pathOrInlineDv": location,
            "offset": 1,
            "sizeInBytes": 44,
            "cardinality": 6,
        }
    )
    assert _native_deletion_vectors(add_actions, [root + "a%20b.parquet"], root) == (
        "delta-deletion-vector-native",
        {0: ("s3://bucket/table root/" + key, 1, 44, 6)},
    )


@pytest.mark.parametrize(
    "location",
    [
        "https://host/table/dv%20x.bin?sig=a%26b%3Dc&x=1",
        "https://host/table/dv.bin?",
    ],
)
def test_native_signed_http_descriptor_is_rejected(location: str) -> None:
    root = "https://host/table/"
    add_actions = actions(
        {
            "storageType": "p",
            "pathOrInlineDv": location,
            "offset": 1,
            "sizeInBytes": 44,
            "cardinality": 6,
        }
    )
    with pytest.raises(ComputeError, match="signed URLs") as e:
        _native_deletion_vectors(add_actions, [root + "a%20b.parquet"], root)
    assert "sig=" not in str(e.value)


def test_native_encoded_question_mark_is_not_a_query() -> None:
    root = "https://host/table/"
    add_actions = actions(
        {
            "storageType": "p",
            "pathOrInlineDv": "https://host/table/dv%3Fx.bin",
            "offset": 1,
            "sizeInBytes": 44,
            "cardinality": 6,
        }
    )
    result = _native_deletion_vectors(add_actions, [root + "a%20b.parquet"], root)
    assert result is not None
    assert list(result[1]) == [0]


def test_native_descriptor_fields_and_widths() -> None:
    dv: dict[str, object] = {
        "storageType": "p",
        "pathOrInlineDv": "/table/dv.bin",
        "offset": 1,
        "sizeInBytes": 44,
        "cardinality": 6,
        "extra": "ignored",
    }
    wide = {"offset": pl.Int64, "sizeInBytes": pl.Int64, "extra": pl.String}
    schema = {
        "storageType": pl.String,
        "pathOrInlineDv": pl.String,
        "cardinality": pl.Int64,
        **wide,
    }
    paths = ["/table/a b.parquet"]

    def widened(dv: dict[str, object]) -> pl.DataFrame:
        return actions(None).with_columns(
            pl.Series("deletion_vector", [dv], dtype=pl.Struct(schema))
        )

    assert _native_deletion_vectors(widened(dv), paths, "/table/") == (
        "delta-deletion-vector-native",
        {0: ("/table/dv.bin", 1, 44, 6)},
    )
    # Values that do not fit the widths the reader needs are errors, not wraparound.
    with pytest.raises(ComputeError, match="descriptor"):
        _native_deletion_vectors(
            widened({**dv, "sizeInBytes": 2**40}), paths, "/table/"
        )
    # A needed field is missing.
    del dv["offset"]
    with pytest.raises(ComputeError, match="schema"):
        _native_deletion_vectors(
            actions(None).with_columns(
                pl.Series(
                    "deletion_vector",
                    [dv],
                    dtype=pl.Struct({k: v for k, v in schema.items() if k != "offset"}),
                )
            ),
            paths,
            "/table/",
        )


def test_native_descriptors_pair_by_position() -> None:
    dv: dict[str, object] = {
        "storageType": "p",
        "pathOrInlineDv": "/table/dv.bin",
        "offset": 1,
        "sizeInBytes": 44,
        "cardinality": 6,
    }
    # The log's escapes need not be what the URI shows: pairing is by order.
    for root, uri in [
        ("/table/", "/table/a b.parquet"),
        ("s3://b/t/", "s3://b/t/a%20b.parquet"),
    ]:
        result = _native_deletion_vectors(actions(dv), [uri], root)
        assert result is not None
        assert list(result[1]) == [0]
    with pytest.raises(ComputeError, match="cannot match"):
        _native_deletion_vectors(actions(dv), ["/table/other.parquet"], "/table/")
    with pytest.raises(ComputeError, match="file_uris"):
        _native_deletion_vectors(actions(dv), [], "/table/")


def test_native_pairing_requires_a_path_boundary() -> None:
    dv: dict[str, object] = {
        "storageType": "p",
        "pathOrInlineDv": "/table/dv.bin",
        "offset": 1,
        "sizeInBytes": 44,
        "cardinality": 6,
    }
    add_actions = actions(dv).with_columns(pl.lit("a.parquet").alias("path"))
    with pytest.raises(ComputeError, match="cannot match"):
        _native_deletion_vectors(add_actions, ["/table/xa.parquet"], "/table/")
    assert _native_deletion_vectors(add_actions, ["/table/a.parquet"], "/table/")


def test_data_file_candidates_reescape_cloud_paths() -> None:
    # delta-rs re-escapes the space but keeps the `%25` of the log's `%253A`.
    assert "ts=2024-01-01%2000%3A00/a.parquet" in _data_file_candidates(
        "ts=2024-01-01%2000%253A00/a.parquet"
    )


@pytest.fixture
def plugin_decoder() -> None:
    """Native descriptors are decoded by the polars-delta plugin."""
    pytest.importorskip("polars_delta")
    from polars.io.delta._plugin import dv_decoder_available

    assert dv_decoder_available()


def _native(vectors: dict[int, tuple[str | bytes, int, int, int]]) -> DeletionFiles:
    return ("delta-deletion-vector-native", vectors)


def bitmap(rows: list[int]) -> bytes:
    assert rows == sorted(set(rows))
    if not rows:
        return struct.pack("<IQ", 1681511377, 0)
    assert max(rows) < 65536
    return struct.pack(
        "<IQIIIHHI", 1681511377, 1, 0, 12346, 1, 0, len(rows) - 1, 16
    ) + struct.pack(f"<{len(rows)}H", *rows)


def frame(rows: list[int]) -> bytes:
    body = bitmap(rows)
    return struct.pack(">I", len(body)) + body + struct.pack(">I", zlib.crc32(body))


@pytest.mark.parametrize("inline", [False, True])
def test_native_scan_deletions(
    tmp_path: Path, inline: bool, plugin_decoder: None
) -> None:
    path = tmp_path / "data.parquet"
    df = pl.DataFrame({"a": range(10)})
    df.write_parquet(path)
    body = bitmap([1, 3, 8])
    if inline:
        location: str | bytes = body
        offset = 0
    else:
        dv_path = tmp_path / "dv.bin"
        dv_path.write_bytes(b"\x01" + frame([1, 3, 8]))
        location, offset = str(dv_path), 1
    lf = pl.scan_parquet(
        path,
        _deletion_files=_native({0: (location, offset, len(body), 3)}),
    )
    expected = df.filter(~pl.col("a").is_in([1, 3, 8]))
    assert_frame_equal(lf.collect(), expected)
    assert_frame_equal(lf.slice(2, 3).collect(), expected.slice(2, 3))
    assert_frame_equal(lf.tail(3).collect(), expected.tail(3))
    assert lf.select(pl.len()).collect().item() == 7


def test_native_lazy_reads_and_source_remapping(
    tmp_path: Path, plugin_decoder: None
) -> None:
    paths = [tmp_path / f"part{i}.parquet" for i in range(2)]
    for i, path in enumerate(paths):
        pl.DataFrame({"a": [i * 10, i * 10 + 1]}).write_parquet(path)
    body = bitmap([0])
    lf = pl.scan_parquet(
        paths,
        # Table statistics prune before reader/DV initialization; Parquet
        # row-group statistics are evaluated after the DV has been loaded.
        _table_statistics=pl.DataFrame(
            {
                "len": pl.Series([2, 2], dtype=pl.UInt32),
                "a_min": [0, 10],
                "a_max": [1, 11],
                "a_nc": pl.Series([0, 0], dtype=pl.UInt32),
            }
        ),
        _deletion_files=_native(
            {
                0: (str(tmp_path / "missing.bin"), 1, len(body), 1),
                1: (body, 0, len(body), 1),
            }
        ),
    )
    assert lf.filter(pl.col("a") >= 10).collect()["a"].to_list() == [11]
    assert lf.filter(pl.col("a") >= 10).slice(0, 1).collect()["a"].to_list() == [11]
    assert lf.filter(pl.col("a") >= 10).tail(1).collect()["a"].to_list() == [11]


def _scan_dv(
    tmp_path: Path, dv_file: bytes, offset: int, size: int, n: int = 3
) -> pl.LazyFrame:
    path = tmp_path / "data.parquet"
    pl.DataFrame({"a": range(10)}).write_parquet(path)
    dv_path = tmp_path / "dv.bin"
    dv_path.write_bytes(dv_file)
    return pl.scan_parquet(
        path,
        _deletion_files=_native({0: (str(dv_path), offset, size, n)}),
    )


def test_native_file_vector_errors(tmp_path: Path, plugin_decoder: None) -> None:
    body = bitmap([1, 3, 8])
    good = frame([1, 3, 8])
    size = len(body)

    # Shared file: a second vector after the first, read at its own offset.
    second = frame([0, 2])
    lf = _scan_dv(
        tmp_path, b"\x01" + good + second, 1 + len(good), len(bitmap([0, 2])), 2
    )
    assert lf.collect()["a"].to_list() == [1, 3, 4, 5, 6, 7, 8, 9]

    # Short read: the frame extends past the end of the file (never a panic).
    with pytest.raises(ComputeError, match="shorter than the vector"):
        _scan_dv(tmp_path, b"\x01" + good[:-3], 1, size).collect()
    # The store may refuse a range that starts at or after the end of the file first.
    short_read = (ComputeError, OSError)
    with pytest.raises(short_read, match=r"shorter than the vector|range"):
        _scan_dv(tmp_path, b"\x01", 1, size).collect()
    with pytest.raises(short_read, match=r"shorter than the vector|range"):
        _scan_dv(tmp_path, b"\x01" + good, 10_000, size).collect()
    # CRC mismatch.
    bad_crc = bytearray(good)
    bad_crc[-1] ^= 1
    with pytest.raises(ComputeError, match="CRC"):
        _scan_dv(tmp_path, b"\x01" + bytes(bad_crc), 1, size).collect()
    # Size prefix disagrees with the descriptor.
    with pytest.raises(ComputeError, match="size mismatch"):
        _scan_dv(tmp_path, b"\x01" + good, 1, size - 1).collect()
    bad_prefix = struct.pack(">I", size + 1) + good[4:]
    with pytest.raises(ComputeError, match="size mismatch"):
        _scan_dv(tmp_path, b"\x01" + bad_prefix, 1, size).collect()
    # Unsupported version byte.
    with pytest.raises(ComputeError, match="version"):
        _scan_dv(tmp_path, b"\x02" + good, 1, size).collect()
    # A frame cannot start at the version byte.
    with pytest.raises(ComputeError, match="offset must follow"):
        _scan_dv(tmp_path, b"\x01" + good, 0, size).collect()


def test_native_bad_vector_does_not_fail_its_file_mates(
    tmp_path: Path, plugin_decoder: None
) -> None:
    # Two vectors share a file, and the second one reaches past its end. Only the
    # scan of the second one may fail.
    good = frame([1, 3, 8])
    size = len(bitmap([1, 3, 8]))
    paths = [tmp_path / f"part{i}.parquet" for i in range(2)]
    for i, path in enumerate(paths):
        pl.DataFrame({"a": range(i * 10, i * 10 + 10)}).write_parquet(path)
    dv_path = tmp_path / "dv.bin"
    dv_path.write_bytes(b"\x01" + good)
    lf = pl.scan_parquet(
        paths,
        _deletion_files=_native(
            {
                0: (str(dv_path), 1, size, 3),
                1: (str(dv_path), 1 + len(good), size, 3),
            }
        ),
    )
    assert lf.head(2).collect()["a"].to_list() == [0, 2]
    with pytest.raises((ComputeError, OSError), match=r"shorter than the vector|range"):
        lf.collect()


_COLLECT_PICKLE = """
import pickle, sys
if sys.argv[2] == "uninstalled":
    sys.modules["polars_delta"] = None
lf = pickle.load(open(sys.argv[1], "rb"))
print(lf.collect()["a"].to_list())
"""


@pytest.mark.parametrize("plugin", ["installed", "uninstalled"])
def test_native_pickled_plan_loads_decoder_in_fresh_process(
    tmp_path: Path, plugin: str, plugin_decoder: None
) -> None:
    import pickle
    import subprocess
    import sys

    path = tmp_path / "data.parquet"
    pl.DataFrame({"a": range(5)}).write_parquet(path)
    body = bitmap([1, 3])
    lf = pl.scan_parquet(path, _deletion_files=_native({0: (body, 0, len(body), 2)}))
    pickled = tmp_path / "lf.pkl"
    pickled.write_bytes(pickle.dumps(lf))

    # The child never scans a Delta table: only the engine's on-demand load can register
    # the decoder.
    child = subprocess.run(
        [sys.executable, "-c", _COLLECT_PICKLE, str(pickled), plugin],
        capture_output=True,
        text=True,
    )
    if plugin == "installed":
        assert child.returncode == 0, child.stderr
        assert child.stdout.strip() == "[0, 2, 4]"
    else:
        assert child.returncode != 0
        assert "polars-delta" in child.stderr
        assert "not installed" in child.stderr
