from __future__ import annotations

import io
import json
from typing import Any

import pyarrow.parquet as pq

import polars as pl
from polars.testing import assert_frame_equal

KEY = b"polars:sortedness"


def file_metadata(f: io.BytesIO) -> dict[bytes, bytes]:
    f.seek(0)
    metadata: dict[bytes, bytes] = pq.ParquetFile(f).metadata.metadata
    return metadata


def sortedness(f: io.BytesIO) -> dict[str, Any] | None:
    value = file_metadata(f).get(KEY)
    if value is None:
        return None
    entry = json.loads(value)
    # The number of rows of the file, for a reader to check the entry against it.
    f.seek(0)
    assert entry.pop("rows") == pq.ParquetFile(f).metadata.num_rows
    return entry  # type: ignore[no-any-return]


def written(df: pl.DataFrame, **kwargs: Any) -> io.BytesIO:
    f = io.BytesIO()
    df.write_parquet(f, **kwargs)
    return f


def test_sortedness_across_row_groups() -> None:
    df = pl.DataFrame(
        {
            "asc": [1, 2, 2, 3, 4, 5],
            "desc": ["f", "e", "d", "c", "c", "a"],
            "by_group": [1, 2, 3, 1, 2, 3],  # sorted in each row group, not over them
            "unsorted": [3, 1, 2, 5, 4, 0],
            "constant": [7, 7, 7, 7, 7, 7],
            "all_null": pl.Series([None] * 6, dtype=pl.Int64),
            "nulls_last": [1, 2, 3, 4, None, None],
            "nulls_first": [None, None, 1, 2, 3, 4],
        }
    )
    f = written(df, row_group_size=3)
    assert sortedness(f) == {
        "version": 1,
        "sorted": [
            {"column": "asc", "descending": False, "nulls_first": False},
            {"column": "desc", "descending": True, "nulls_first": False},
            {"column": "nulls_last", "descending": False, "nulls_first": False},
            {"column": "nulls_first", "descending": False, "nulls_first": True},
        ],
        "constant": ["constant", "all_null"],
        "parted": [],
    }
    f.seek(0)
    assert_frame_equal(pl.read_parquet(f), df)


def test_row_groups_out_of_order_are_not_sorted() -> None:
    df = pl.DataFrame({"a": [4, 5, 6, 1, 2, 3], "b": [1, 2, 3, 4, 5, 6]})
    md = sortedness(written(df, row_group_size=3))
    assert md is not None
    assert [s["column"] for s in md["sorted"]] == ["b"]


def test_no_entry_without_facts() -> None:
    df = pl.DataFrame({"a": [2, 1, 3], "b": [3, 1, 2]})
    assert sortedness(written(df)) is None
    # And not when detection is off.
    df = pl.DataFrame({"a": [1, 2, 3]})
    assert sortedness(written(df, detect_sorting=False)) is None


def test_plan_sortedness_is_the_file_order() -> None:
    df = pl.DataFrame({"a": [2, 1, 2, 1], "b": [3, 9, 1, 2], "c": [0, 0, 0, 0]})
    f = io.BytesIO()
    df.lazy().sort("a", "b").sink_parquet(f, detect_sorting=False)
    assert sortedness(f) == {
        "version": 1,
        "sorted": [
            {"column": "a", "descending": False, "nulls_first": True},
            {"column": "b", "descending": False, "nulls_first": True},
        ],
        "constant": [],
        "parted": [],
    }


def test_other_readers_are_unaffected() -> None:
    df = pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    f = written(df)
    assert KEY in file_metadata(f)
    f.seek(0)
    assert_frame_equal(pl.from_arrow(pq.read_table(f)), df)  # type: ignore[arg-type]
    f.seek(0)
    assert_frame_equal(pl.read_parquet(f), df)
    f.seek(0)
    assert_frame_equal(pl.scan_parquet(f).collect(), df)


def test_user_metadata_is_written_alongside() -> None:
    df = pl.DataFrame({"a": [1, 2, 3]})
    f = written(df, metadata={"mine": "yes"})
    md = file_metadata(f)
    assert md[b"mine"] == b"yes"
    assert KEY in md
    assert b"ARROW:schema" in md


def test_user_entry_of_the_same_name_is_replaced() -> None:
    # The writer owns the key: an entry copied from another file (here by
    # `write_parquet(metadata=read_parquet_metadata(...))`) or made up is never kept.
    sorted_df = pl.DataFrame({"a": [1, 2, 3]})
    stale = file_metadata(written(sorted_df))[KEY].decode()
    assert json.loads(stale)["rows"] == 3

    # Of another length: the file's own.
    f = written(sorted_df.head(2), metadata={"polars:sortedness": stale})
    assert json.loads(file_metadata(f)[KEY])["rows"] == 2
    # Nothing to say about the file: no entry.
    f = written(pl.DataFrame({"a": [3, 1, 2]}), metadata={"polars:sortedness": stale})
    assert KEY not in file_metadata(f)
    f = written(sorted_df, metadata={"polars:sortedness": "mine"})
    assert json.loads(file_metadata(f)[KEY])["sorted"][0]["column"] == "a"
    # Also when detection is off.
    f = written(sorted_df, metadata={"polars:sortedness": stale}, detect_sorting=False)
    assert KEY not in file_metadata(f)
