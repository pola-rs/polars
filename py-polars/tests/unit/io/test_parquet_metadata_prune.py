from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import polars as pl
from polars._plr import _parquet_metadata_pruned_json
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from pathlib import Path

    from tests.conftest import PlMonkeyPatch


@pytest.mark.write_disk
def test_pruned_metadata(tmp_path: Path) -> None:
    path = tmp_path / "t.parquet"
    pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6], "c": [7, 8, 9]}).write_parquet(path)

    # Project [a, b], predicate [a]: only a, b survive; stats only on a.
    # `ParquetType` is a serde-tagged enum: each entry is a
    # `{"PrimitiveType": {...}}` or `{"GroupType": {...}}` single-key dict;
    # the column name lives in the variant's inner `field_info.name`.
    meta = json.loads(_parquet_metadata_pruned_json(str(path), ["a", "b"], ["a"]))
    names = [
        next(iter(f.values()))["field_info"]["name"]
        for f in meta["schema_descr"]["fields"]
    ]
    assert names == ["a", "b"]
    cols = meta["row_groups"][0]["columns"]
    assert cols[0]["statistics"] is not None
    assert cols[1]["statistics"] is None

    # Empty predicate drops all stats.
    meta = json.loads(_parquet_metadata_pruned_json(str(path), ["a", "b", "c"], []))
    assert all(c["statistics"] is None for c in meta["row_groups"][0]["columns"])


@pytest.mark.write_disk
def test_pruned_metadata_keeps_column_orders(tmp_path: Path) -> None:
    # One order per leaf of the pruned schema, in leaf order: `s` has two leaves.
    path = tmp_path / "t.parquet"
    pl.DataFrame({"a": [1], "s": [{"x": 1.5, "y": "y"}], "b": ["b"]}).write_parquet(
        path
    )

    meta = json.loads(_parquet_metadata_pruned_json(str(path), ["s", "b"], ["b"]))
    assert meta["column_orders"] == [
        {"TypeDefinedOrder": "Signed"},
        {"TypeDefinedOrder": "Unsigned"},
        {"TypeDefinedOrder": "Unsigned"},
    ]
    # The exactness flags travel; this writer leaves them unset.
    stats = meta["row_groups"][0]["columns"][2]["statistics"]
    assert stats["is_min_value_exact"] is None
    assert stats["is_max_value_exact"] is None


@pytest.mark.write_disk
@pytest.mark.parametrize("mapped", [False, True])
def test_pruned_metadata_keeps_arrow_schema_hints(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, mapped: bool
) -> None:
    # `Array` and the time zone are only in the `ARROW:schema` hint.
    def field(name: str, dtype: pa.DataType, id: int) -> pa.Field:
        return pa.field(name, dtype, metadata={"PARQUET:field_id": str(id)})

    schema = pa.schema(
        [
            field("arr", pa.list_(field("element", pa.int64(), 10), 2), 1),
            field("ts", pa.timestamp("us", "Europe/Amsterdam"), 2),
            field("b", pa.int64(), 3),
        ]
    )
    path = tmp_path / "t.parquet"
    pq.write_table(
        pa.table(
            {
                "arr": [[1, 2]],
                "ts": [datetime(2025, 1, 1, tzinfo=UTC)],
                "b": [1],
            },
            schema=schema,
        ),
        path,
    )

    lf = pl.scan_parquet(
        path,
        _column_mapping=("iceberg-column-mapping", schema) if mapped else None,
        extra_columns="ignore",
    ).select("arr", "ts")
    expected = lf.collect()
    assert expected.schema == {
        "arr": pl.Array(pl.Int64, 2),
        "ts": pl.Datetime("us", "Europe/Amsterdam"),
    }

    plmonkeypatch.setenv("POLARS_PRUNE_PARQUET_METADATA", "1")

    assert_frame_equal(lf.collect(), expected)
    assert lf._ldf._retained_parquet_footers(columns=True) == [[(0, 2)]]


@pytest.mark.write_disk
def test_pruned_metadata_keeps_union_hint(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    # Unions are stored as structs; only the `ARROW:schema` hint turns them back.
    dtype = pl.Union({"i": pl.Int64, "s": pl.String})
    path = tmp_path / "t.parquet"
    pl.DataFrame({"u": pl.Series([1, "a"], dtype=dtype), "b": [1, 2]}).write_parquet(
        path
    )

    lf = pl.scan_parquet(path).select("u")
    expected = lf.collect()
    assert expected.schema == {"u": dtype}

    plmonkeypatch.setenv("POLARS_PRUNE_PARQUET_METADATA", "1")

    assert_frame_equal(lf.collect(), expected)
    # The two variant leaves of `u`, not `b`.
    assert lf._ldf._retained_parquet_footers(columns=True) == [[(0, 2)]]
