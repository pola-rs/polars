from __future__ import annotations

import pytest

import polars as pl
from polars.exceptions import ComputeError
from polars.io.delta._deletion_vectors import (
    _data_file_candidates,
    _decode_z85,
    _native_deletion_vectors,
)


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
