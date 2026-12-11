from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, cast

import pytest
from hypothesis import given
from hypothesis.strategies import booleans

import polars as pl
from polars.testing import assert_frame_equal
from polars.testing.parametric.strategies import column, dataframes

if TYPE_CHECKING:
    from pathlib import Path

    import pyarrow as pa

    from polars._typing import UniqueKeepStrategy
    from tests.conftest import PlMonkeyPatch


@pytest.mark.write_disk
@pytest.mark.slow
def test_streaming_out_of_core_unique(
    io_files_path: Path, tmp_path: Path, plmonkeypatch: PlMonkeyPatch, capfd: Any
) -> None:
    morsel_size = os.environ.get("POLARS_IDEAL_MORSEL_SIZE")
    if morsel_size is not None and int(morsel_size) < 1000:
        pytest.skip("test is too slow for small morsel sizes")

    tmp_path.mkdir(exist_ok=True)
    plmonkeypatch.setenv("POLARS_TEMP_DIR", str(tmp_path))
    plmonkeypatch.setenv("POLARS_FORCE_OOC", "1")
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    plmonkeypatch.setenv("POLARS_STREAMING_GROUPBY_SPILL_SIZE", "256")
    df = pl.read_csv(io_files_path / "foods*.csv")
    # this creates 10M rows
    q = df.lazy()
    q = q.join(q, how="cross").select(df.columns).head(10_000)

    # uses out-of-core unique
    df1 = q.join(q.head(1000), how="cross").unique().collect(engine="streaming")
    # this ensures the cross join gives equal result but uses the in-memory unique
    df2 = q.join(q.head(1000), how="cross").collect(engine="streaming").unique()
    assert df1.shape == df2.shape

    # TODO: Re-enable this check when this issue is fixed: https://github.com/pola-rs/polars/issues/10466
    _ = capfd.readouterr().err
    # assert "OOC group_by started" in err


def test_streaming_unique() -> None:
    df = pl.DataFrame({"a": [1, 2, 2, 2], "b": [3, 4, 4, 4], "c": [5, 6, 7, 7]})
    q = df.lazy().unique(subset=["a", "c"], maintain_order=False).sort(["a", "b", "c"])
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))

    q = df.lazy().unique(subset=["b", "c"], maintain_order=False).sort(["a", "b", "c"])
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))

    q = df.lazy().unique(subset=None, maintain_order=False).sort(["a", "b", "c"])
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


def test_streaming_unique_list_of_struct_with_decimal_26505() -> None:
    df = pl.DataFrame(
        {"a": [[{"f0": None, "f1": b"x"}]]},
        schema={
            "a": pl.List(
                pl.Struct(
                    [pl.Field("f0", pl.Decimal(10, 2)), pl.Field("f1", pl.Binary())]
                )
            )
        },
    )
    result = df.lazy().unique(maintain_order=True).collect(engine="streaming")
    assert_frame_equal(result, df)


@pytest.mark.slow
@given(
    df=dataframes(cols=[column("key")]), descending=booleans(), nulls_last=booleans()
)
@pytest.mark.parametrize("maintain_order", [False, True])
@pytest.mark.parametrize("keep", ["any", "first"])
def test_sorted_streaming_unique_vs_in_memory(
    df: pl.DataFrame,
    descending: bool,
    nulls_last: bool,
    maintain_order: bool,
    keep: UniqueKeepStrategy,
) -> None:
    df = df.sort("key", descending=descending, nulls_last=nulls_last)
    lf = (
        df.lazy()
        .set_sorted("key", descending=descending, nulls_last=nulls_last)
        .unique("key", keep=keep, maintain_order=maintain_order)
    )
    dot = lf.show_graph(engine="streaming", plan_stage="physical", raw_output=True)
    assert isinstance(dot, str)
    assert "sorted-unique" in dot

    assert_frame_equal(
        lf.collect(engine="streaming"),
        lf.collect(engine="in-memory"),
        check_row_order=maintain_order,
    )


@pytest.mark.slow
@given(
    df=dataframes(cols=[column("key1"), column("key2")]),
    descending=booleans(),
    nulls_last=booleans(),
)
@pytest.mark.parametrize("maintain_order", [False, True])
@pytest.mark.parametrize("keep", ["any", "first"])
def test_sorted_streaming_unique_vs_in_memory_multikey(
    df: pl.DataFrame,
    descending: bool,
    nulls_last: bool,
    maintain_order: bool,
    keep: UniqueKeepStrategy,
) -> None:
    df = df.sort(["key1", "key2"], descending=descending, nulls_last=nulls_last)
    lf = (
        df.lazy()
        .set_sorted(["key1", "key2"], descending=descending, nulls_last=nulls_last)
        .unique(["key1", "key2"], keep=keep, maintain_order=maintain_order)
    )
    dot = lf.show_graph(engine="streaming", plan_stage="physical", raw_output=True)
    assert isinstance(dot, str)
    assert "sorted-unique" in dot

    assert_frame_equal(
        lf.collect(engine="streaming"),
        lf.collect(engine="in-memory"),
        check_row_order=maintain_order,
    )


def test_streaming_is_first_distinct_many_keys() -> None:
    n = 200_000
    k = pl.int_range(n, eager=True) * 7919 % 50_000
    k = k.scatter(range(0, n, 97), None)
    q = pl.LazyFrame({"k": k, "v": range(n)}).filter(pl.col("k").is_first_distinct())
    assert_frame_equal(
        q.collect(engine="streaming"),
        q.collect(engine="in-memory"),
        check_row_order=False,
    )


@pytest.mark.parametrize("subset", [["k"], ["k", "g"], None])
def test_streaming_unique_keep_last_maintain_order(subset: list[str] | None) -> None:
    n = 200_000
    i = pl.int_range(n, eager=True)
    # The keys of the first rows don't occur again, so they must survive every
    # compaction.
    k = (i * 7919 % 50_000).zip_with(i >= n // 10, i % 1000 + 50_000)
    k = k.scatter(range(0, n, 97), None)
    lf = pl.LazyFrame({"k": k, "g": i % 3, "v": i, "s": i.cast(pl.String)})
    if subset is None:
        lf = lf.select("k", "g")
    q = lf.unique(subset, keep="last", maintain_order=True)

    dot = q.show_graph(engine="streaming", plan_stage="physical", raw_output=True)
    assert isinstance(dot, str)
    assert "unique-last" in dot
    assert "in-memory-map" not in dot

    is_last = pl.struct(subset or ["k", "g"]).is_last_distinct()
    assert_frame_equal(q.collect(), lf.filter(is_last).collect())


def test_streaming_unique_keep_last_maintain_order_shares_strings() -> None:
    n = 4096
    # All rows refer to one copy of the string.
    s = pl.Series("s", ["x" * n]).new_from_index(0, 2 * n)
    lf = pl.LazyFrame({"k": [*range(n), *range(n)], "s": s})
    q = lf.unique("k", keep="last", maintain_order=True)

    dot = q.show_graph(engine="streaming", plan_stage="physical", raw_output=True)
    assert isinstance(dot, str)
    assert "unique-last" in dot

    buffer_sizes: dict[int, int] = {}
    for chunk in q.collect()["s"].get_chunks():
        arr = chunk.to_arrow(compat_level=pl.CompatLevel.newest())
        for buffer in arr.buffers()[2:]:
            buffer_sizes[buffer.address] = buffer.size
    # A copy of the string per row would take 16 MiB.
    assert sum(buffer_sizes.values()) < 2**20


@pytest.mark.parametrize(
    ("offset", "length"),
    [(0, 1), (-1, 1), (5, 2), (-5, 2), (3, None), (-3, None), (5000, 5)],
)
def test_streaming_unique_keep_last_maintain_order_slice(
    offset: int, length: int | None
) -> None:
    n = 4096
    i = pl.int_range(n + 1, eager=True)
    lf = pl.LazyFrame({"k": i % n, "l": i.repeat_by(256)})
    q = lf.unique("k", keep="last", maintain_order=True)
    sliced = q.slice(offset, length)

    dot = sliced.show_graph(engine="streaming", plan_stage="physical", raw_output=True)
    assert isinstance(dot, str)
    assert "unique-last" in dot
    assert 'label="slice' not in dot

    out = sliced.collect()
    assert_frame_equal(out, q.collect().slice(offset, length))
    # The node gathers only the rows of the slice.
    for chunk in out["l"].get_chunks():
        values = cast("pa.LargeListArray", chunk.to_arrow()).values
        assert len(values) <= 256 * out.height


def test_streaming_unique_keep_last_maintain_order_empty_slice() -> None:
    lf = pl.LazyFrame({"k": [1, 2, 1], "v": [0, 1, 2]})
    # The optimizer combines the slices into an empty one.
    q = lf.unique("k", keep="last", maintain_order=True).head(1).slice(1, 1)

    dot = q.show_graph(engine="streaming", plan_stage="physical", raw_output=True)
    assert isinstance(dot, str)
    assert "unique-last" in dot
    # A slice node ends the query without reading the input.
    assert 'label="slice' in dot

    assert_frame_equal(q.collect(), lf.clear().collect())


def test_sorted_streaming_unique_keep_last_maintain_order() -> None:
    lf = pl.LazyFrame(
        {"k": [None, 1, 1, 2, 2, 2, 3], "v": [0, 1, 2, 3, 4, 5, 6]}
    ).set_sorted("k")
    q = lf.unique("k", keep="last", maintain_order=True)

    dot = q.show_graph(engine="streaming", plan_stage="physical", raw_output=True)
    assert isinstance(dot, str)
    assert "sorted-group-by" in dot

    expected = pl.DataFrame({"k": [None, 1, 2, 3], "v": [0, 2, 5, 6]})
    assert_frame_equal(q.collect(), expected)


def test_streaming_unique_keep_last_maintain_order_object_key() -> None:
    keys = pl.Series("k", [1, 2, 1], dtype=pl.Object)
    lf = pl.LazyFrame([keys, pl.Series("v", [0, 1, 2])])
    result = lf.unique("k", keep="last", maintain_order=True).collect()
    assert result["v"].to_list() == [1, 2]


def test_sorted_streaming_unique_keep_last_maintain_order_object_key() -> None:
    # The keys of the first two rows are equal.
    keys = pl.Series("k", [1, True, 2], dtype=pl.Object)
    lf = pl.LazyFrame([keys, pl.Series("v", [0, 1, 2])]).set_sorted("k")
    result = lf.unique("k", keep="last", maintain_order=True).collect()
    assert [(type(k), v) for k, v in result.rows()] == [(bool, 1), (int, 2)]
