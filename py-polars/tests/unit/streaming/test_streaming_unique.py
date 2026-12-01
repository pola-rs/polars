from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import pytest
from hypothesis import given
from hypothesis.strategies import booleans

import polars as pl
from polars.testing import assert_frame_equal
from polars.testing.parametric.strategies import column, dataframes

if TYPE_CHECKING:
    from pathlib import Path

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
    assert "parted-unique" in dot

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
    assert "parted-unique" in dot

    assert_frame_equal(
        lf.collect(engine="streaming"),
        lf.collect(engine="in-memory"),
        check_row_order=maintain_order,
    )


def _physical_plan(lf: pl.LazyFrame) -> str:
    dot = lf.show_graph(engine="streaming", plan_stage="physical", raw_output=True)
    assert isinstance(dot, str)
    return dot


def test_parted_unique_keys_in_any_order_of_the_sorted_prefix() -> None:
    df = pl.DataFrame(
        {"a": [1, 1, 2, 2, 2], "b": [1, 2, 1, 1, 3], "c": [1, 2, 3, 4, 5]}
    )
    lf = df.lazy().set_sorted(["a", "b"]).unique(["b", "a"], keep="first")
    assert "parted-unique" in _physical_plan(lf)
    assert_frame_equal(
        lf.collect(engine="streaming"),
        lf.collect(engine="in-memory"),
        check_row_order=False,
    )

    # Not a prefix of the sorted columns.
    lf = df.lazy().set_sorted(["a", "b"]).unique(["b"], keep="first")
    assert "parted-unique" not in _physical_plan(lf)


def test_parted_unique_after_group_by_on_the_same_keys() -> None:
    lf = (
        pl.LazyFrame({"a": [1, 2, 1, 2, 1], "b": [1, 1, 2, 2, 1], "c": range(5)})
        .group_by("a", "b")
        .agg(pl.col("c").sum())
    )
    q = lf.unique(["b", "a"], keep="any")
    assert "parted-unique" in _physical_plan(q)
    assert_frame_equal(
        q.collect(engine="streaming"),
        lf.collect(engine="in-memory"),
        check_row_order=False,
    )

    # Only the exact set of the group keys.
    assert "parted-unique" not in _physical_plan(lf.unique(["a"], keep="any"))


def test_parted_unique_with_a_constant_key() -> None:
    lf = (
        pl.LazyFrame({"a": [1, 1, 2, 1], "b": [1, 1, 2, 3], "c": range(4)})
        .filter(pl.col("a") == 1)
        .set_sorted("b")
        .unique(["a", "b"], keep="first")
    )
    assert "parted-unique" in _physical_plan(lf)
    assert_frame_equal(
        lf.collect(engine="streaming"),
        lf.collect(engine="in-memory"),
        check_row_order=False,
    )


def test_sorted_group_by_with_a_constant_key() -> None:
    lf = (
        pl.LazyFrame({"a": [1, 1, 2, 1], "b": [1, 1, 2, 3], "c": range(4)})
        .filter(pl.col("a") == 1)
        .set_sorted("b")
        .group_by("a", "b")
        .agg(pl.col("c").sum())
    )
    assert "sorted-group-by" in _physical_plan(lf)
    assert_frame_equal(
        lf.collect(engine="streaming"),
        lf.collect(engine="in-memory"),
        check_row_order=False,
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


@pytest.mark.parametrize("engine", ["streaming", "in-memory"])
def test_map_groups_output_has_no_parted_keys(engine: pl.QueryExecutionEngine) -> None:
    lf = (
        pl.LazyFrame({"g": [1, 2]})
        .group_by("g")
        .map_groups(lambda df: pl.DataFrame({"g": [1, 2, 1]}), schema={"g": pl.Int64})
        .unique("g")
    )
    assert "parted-unique" not in _physical_plan(lf)
    assert lf.collect(engine=engine).height == 2


@pytest.mark.parametrize("engine", ["streaming", "in-memory"])
def test_map_groups_rewriting_a_constant_key_keeps_the_sort(
    engine: pl.QueryExecutionEngine,
) -> None:
    lf = (
        pl.LazyFrame({"c": [1, 1, 2], "v": [0, 1, 2]})
        .filter(pl.col("c") == 1)
        .group_by("c")
        .map_groups(
            lambda df: pl.DataFrame({"c": [3, 2, 1]}), schema={"c": pl.Int64}
        )
        .sort("c")
    )
    assert lf.collect(engine=engine)["c"].to_list() == [1, 2, 3]


def test_unique_on_an_empty_subset_after_a_group_by() -> None:
    import polars.selectors as cs

    lf = (
        pl.LazyFrame({"a": [1, 2, 1], "c": range(3)})
        .group_by("a")
        .agg(pl.col("c").sum())
    )
    q = lf.unique(subset=cs.by_name(), keep="any")
    assert "parted-unique" not in _physical_plan(q)
    assert_frame_equal(
        q.collect(engine="streaming"),
        q.collect(engine="in-memory"),
        check_row_order=False,
    )


def test_parted_unique_after_group_by_with_a_constant_key() -> None:
    lf = (
        pl.LazyFrame({"a": [1, 2, 1], "b": [1, 1, 2], "c": range(3)})
        .filter(pl.col("b") == 1)
        .group_by("a", "b")
        .agg(pl.col("c").sum())
    )
    q = lf.unique(["a", "b"], keep="any")
    assert "parted-unique" in _physical_plan(q)
    assert_frame_equal(
        q.collect(engine="streaming"),
        lf.collect(engine="in-memory"),
        check_row_order=False,
    )
