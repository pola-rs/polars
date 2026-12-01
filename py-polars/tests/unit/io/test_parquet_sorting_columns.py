from __future__ import annotations

import io

import pyarrow.parquet as pq
import pytest

import polars as pl
from polars.testing import assert_frame_equal


def sorting_columns(
    data: bytes | io.BytesIO, row_group: int = 0
) -> list[tuple[int, bool, bool]]:
    if isinstance(data, io.BytesIO):
        data.seek(0)
    md = pq.ParquetFile(data).metadata.row_group(row_group)
    return [(s.column_index, s.descending, s.nulls_first) for s in md.sorting_columns]


def written(df: pl.DataFrame, **kwargs: object) -> io.BytesIO:
    f = io.BytesIO()
    df.write_parquet(f, **kwargs)  # type: ignore[arg-type]
    return f


def test_detected_sorting_columns() -> None:
    df = pl.DataFrame(
        {
            "asc": [1, 2, 2, 3, 4],
            "unsorted": [3, 1, 2, 5, 4],
            "desc": ["e", "d", "d", "b", "a"],
            "nulls_first": [None, None, 1.5, 2.5, 3.5],
            "nulls_last": [5, 4, 3, None, None],
            "interleaved": [1, None, 2, None, 3],
            "constant": [7, 7, 7, 7, 7],
            "nan": [1.0, 2.0, float("nan"), 4.0, 5.0],
            "nested": [[1], [2], [3], [4], [5]],
        }
    )
    f = written(df)
    assert sorting_columns(f) == [
        (0, False, False),
        (2, True, False),
        (3, False, True),
        (4, True, False),
    ]
    f.seek(0)
    assert_frame_equal(pl.read_parquet(f), df)


def test_sorting_columns_leaf_index_after_nested_column() -> None:
    df = pl.DataFrame(
        {
            "s": [{"x": 1, "y": 5}, {"x": 2, "y": 4}, {"x": 3, "y": 3}],
            "a": [1, 2, 3],
        }
    )
    # The struct has two leaves, so `a` is the third Parquet column: its leaf index is not its
    # top-level index, which Polars readers up to 1.30 compare it with. It is not stated.
    assert sorting_columns(written(df)) == []
    df = df.select("a", "s")
    assert sorting_columns(written(df)) == [(0, False, False)]


def test_sorting_columns_per_row_group() -> None:
    df = pl.DataFrame({"a": [1, 2, 3, 4, 6, 5], "b": [1, 2, 3, 4, 5, 6]})
    f = written(df, row_group_size=3)
    assert sorting_columns(f, 0) == [(0, False, False), (1, False, False)]
    assert sorting_columns(f, 1) == [(1, False, False)]


def test_detect_sorting_off() -> None:
    df = pl.DataFrame({"a": [1, 2, 3]})
    assert sorting_columns(written(df, detect_sorting=False)) == []


def test_plan_sortedness_lexicographic() -> None:
    # `b` is not sorted on its own: only the plan knows the files rows are sorted by (a, b).
    df = pl.DataFrame({"a": [2, 1, 2, 1], "b": [3, 9, 1, 2]})
    for detect_sorting in (True, False):
        f = io.BytesIO()
        df.lazy().sort("a", "b").sink_parquet(f, detect_sorting=detect_sorting)
        # `sort` puts nulls first. Only the first key is stated: readers up to 1.30 would mark
        # `b` as sorted on its own.
        assert sorting_columns(f) == [(0, False, True)]
        f.seek(0)
        assert pl.read_parquet(f).rows() == [(1, 2), (1, 9), (2, 1), (2, 3)]


def test_plan_sortedness_needs_maintain_order() -> None:
    df = pl.DataFrame({"a": [2, 1, 2, 1], "b": [3, 9, 1, 2]})
    f = io.BytesIO()
    df.lazy().sort("a", "b").sink_parquet(f, maintain_order=False)
    # The rows may reach the file in any order: the plan's order is not stated.
    assert (0, False, True) not in sorting_columns(f)
    assert all(column != 1 for column, _, _ in sorting_columns(f))


def test_plan_sortedness_descending_with_nulls() -> None:
    df = pl.DataFrame({"a": [None, 1, 3, 2, None], "b": [1, 2, 3, 4, 5]})
    f = io.BytesIO()
    df.lazy().sort("a", descending=True, nulls_last=True).sink_parquet(f)
    assert sorting_columns(f)[0] == (0, True, False)


def test_sorting_columns_not_stated_for_unordered_types() -> None:
    n = 3
    df = pl.DataFrame(
        {
            "i128": pl.Series([-2, -1, 1], dtype=pl.Int128),
            "enum": pl.Series(["a", "b", "c"], dtype=pl.Enum(["c", "b", "a"])),
            "struct": [{"x": 1}, {"x": 2}, {"x": 3}],
        }
    )
    assert df.height == n
    # Int128 is written as bytes that Parquet orders as unsigned, an enum by its string.
    assert sorting_columns(written(df)) == []
    f = io.BytesIO()
    df.lazy().sort("i128").sink_parquet(f)
    assert sorting_columns(f) == []
    f = io.BytesIO()
    df.lazy().sort("enum").sink_parquet(f)
    assert sorting_columns(f) == []


def test_sink_arrow_schema_in_another_order_is_rejected() -> None:
    import pyarrow as pa

    df = pl.DataFrame({"a": [1, 2, 3], "b": [3, 2, 1]})
    schema = pa.schema([("b", pa.int64()), ("a", pa.int64())])
    with pytest.raises(pl.exceptions.PolarsError, match="schema names"):
        df.lazy().sort("a").sink_parquet(io.BytesIO(), arrow_schema=schema)
