from __future__ import annotations

import io
import json
from typing import Any

import pyarrow as pa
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
    # And the `created_by` of the writer of the file.
    assert entry.pop("created_by") == pq.ParquetFile(f).metadata.created_by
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


def test_nulls_at_both_ends_are_not_sorted() -> None:
    df = pl.DataFrame({"a": [None, None, 1, 2, None, None]})
    f = written(df, row_group_size=2)
    assert sortedness(f) is None
    f.seek(0)
    # The claim "ascending, nulls first" would let this sort be skipped.
    lf = pl.scan_parquet(f).sort("a")
    assert "SORT" in lf.explain()
    assert lf.collect()["a"].to_list() == [None, None, None, None, 1, 2]
    # Values ending in a null after leading nulls.
    f = written(pl.DataFrame({"a": [None, None, 1, 2, 3, None]}), row_group_size=2)
    assert sortedness(f) is None


def test_time_key_narrowed_on_export_does_not_state_later_keys() -> None:
    df = pl.DataFrame(
        {"t": [1, 2], "i": [2, 1]}, schema={"t": pl.Int64, "i": pl.Int64}
    ).with_columns(pl.col("t").cast(pl.Time))
    f = io.BytesIO()
    schema = pa.schema([("t", pa.time64("us")), ("i", pa.int64())])
    df.lazy().sort("t", "i").sink_parquet(f, arrow_schema=schema, detect_sorting=False)
    f.seek(0)
    # Both nanosecond times are written as the same microsecond time.
    assert pl.read_parquet(f)["t"].dt.nanosecond().to_list() == [0, 0]
    md = sortedness(f)
    assert md is None or all(s["column"] not in ("t", "i") for s in md["sorted"])
    f.seek(0)
    out = pl.scan_parquet(f).sort("t", "i").collect()
    assert out["i"].to_list() == [1, 2]


def test_copied_arrow_schema_with_other_enum_order_is_not_trusted() -> None:
    first = io.BytesIO()
    pl.DataFrame(
        {"s": ["z", "y", "x"]}, schema={"s": pl.Enum(["z", "y", "x"])}
    ).write_parquet(first)
    first.seek(0)
    second = io.BytesIO()
    pl.DataFrame({"s": ["x", "y", "z"]}).write_parquet(
        second, metadata=pl.read_parquet_metadata(first)
    )
    assert sortedness(second) is None
    second.seek(0)
    out = pl.scan_parquet(second).sort("s", nulls_last=True).collect()
    assert out["s"].to_list() == ["z", "y", "x"]


def test_entry_repeats_the_created_by_of_the_file() -> None:
    f = written(pl.DataFrame({"a": [1, 2, 3]}))
    f.seek(0)
    created_by = pq.ParquetFile(f).metadata.created_by
    # The string is as parquet-java parses it (`app version x (build y)`).
    assert created_by.startswith("Polars")
    assert created_by.endswith(")")
    assert json.loads(file_metadata(f)[KEY])["created_by"] == created_by
