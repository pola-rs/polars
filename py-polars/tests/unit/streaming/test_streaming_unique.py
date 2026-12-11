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

    from polars._typing import EngineType, UniqueKeepStrategy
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


def test_streaming_unique_after_gather_with_signed_indices() -> None:
    payload = pl.LazyFrame({"a": [0, 1], "b": [0, 1]}).sort("a", "b")
    indices = pl.LazyFrame({"i": [-1, 0, 1]}, schema={"i": pl.Int64}).sort("i")
    q = payload.gather(indices).unique(["b", "a"], keep="first", maintain_order=True)

    assert_frame_equal(
        q.collect(engine="streaming"), pl.DataFrame({"a": [1, 0], "b": [1, 0]})
    )


def test_streaming_unique_after_gather_with_descending_indices_and_nulls() -> None:
    payload = pl.LazyFrame({"a": [None, 1], "b": [None, 1]}).sort("a", "b")
    indices = pl.LazyFrame({"i": [None, 1, 0]}, schema={"i": pl.UInt32}).sort(
        "i", descending=True
    )
    q = payload.gather(indices).unique(["b", "a"], keep="first", maintain_order=True)

    assert_frame_equal(
        q.collect(engine="streaming"),
        pl.DataFrame({"a": [None, 1], "b": [None, 1]}),
    )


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
def test_map_groups_output_has_no_parted_keys(engine: EngineType) -> None:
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
    engine: EngineType,
) -> None:
    lf = (
        pl.LazyFrame({"c": [1, 1, 2], "v": [0, 1, 2]})
        .filter(pl.col("c") == 1)
        .group_by("c")
        .map_groups(lambda df: pl.DataFrame({"c": [3, 2, 1]}), schema={"c": pl.Int64})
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
    # An error as in memory, not a panic in the parted unique node.
    engines: list[EngineType] = ["streaming", "in-memory"]
    for engine in engines:
        with pytest.raises(
            pl.exceptions.ComputeError, match="at least one key is required"
        ):
            q.collect(engine=engine)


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


def _same_in_both_engines(lf: pl.LazyFrame, *, check_row_order: bool = False) -> None:
    assert_frame_equal(
        lf.collect(engine="streaming"),
        lf.collect(engine="in-memory"),
        check_row_order=check_row_order,
    )


@pytest.mark.parametrize("maintain_order", [False, True])
def test_parted_unique_across_many_morsels(
    plmonkeypatch: PlMonkeyPatch, maintain_order: bool
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "64")
    n = 3000
    df = pl.DataFrame(
        {
            "a": pl.int_range(n, eager=True) // 700,
            "b": pl.int_range(n, eager=True) % 700 // 250,
            "c": pl.int_range(n, eager=True),
        }
    )
    # Hinted multi-key input: runs of equal keys cross the morsel borders.
    lf = (
        df.lazy()
        .set_sorted(["a", "b"])
        .unique(["a", "b"], maintain_order=maintain_order, keep="first")
    )
    assert "parted-unique" in _physical_plan(lf)
    _same_in_both_engines(lf, check_row_order=maintain_order)

    # Group-by output, parted on its keys.
    g = (
        df.lazy()
        .group_by("a", "b", maintain_order=True)
        .agg(pl.col("c").sum())
        .unique(["b", "a"], maintain_order=maintain_order, keep="any")
    )
    assert "parted-unique" in _physical_plan(g)
    _same_in_both_engines(g)


def test_constants_on_the_null_extended_side_of_a_join() -> None:
    left = pl.LazyFrame({"id": [1, 2, 3, 4], "x": [4, 3, 2, 1]})
    right = pl.LazyFrame({"id": [1, 2], "k": [7, 7], "y": [1, 2]}).filter(
        pl.col("k") == 7
    )
    for how, order in [("left", "left"), ("right", "right"), ("full", "none")]:
        j = left.join(right, on="id", how=how, maintain_order=order)  # type: ignore[arg-type]
        _same_in_both_engines(j.select("k").unique())
        _same_in_both_engines(j.sort("k", "id", nulls_last=True), check_row_order=True)
        _same_in_both_engines(j.sort("id", "k", nulls_last=True), check_row_order=True)
    j = right.join(left, on="id", how="left", maintain_order="left")
    _same_in_both_engines(j.select("x").unique())


def test_facts_through_union_explode_rename_and_unordered_distinct() -> None:
    lf = pl.LazyFrame({"a": [1, 1, 2, 2], "b": [1, 2, 1, 2], "c": [1, 1, 1, 2]})

    u = pl.concat([lf.filter(pl.col("c") == 1), lf.filter(pl.col("c") == 2)])
    _same_in_both_engines(u.select("c").unique())
    _same_in_both_engines(u.sort("c", "a", "b"), check_row_order=True)

    e = (
        lf.group_by("a", maintain_order=True)
        .agg(pl.col("b"))
        .explode("b")
        .select("a")
        .unique()
    )
    _same_in_both_engines(e)

    r = (
        lf.group_by(pl.col("a").alias("z"), "b", maintain_order=True)
        .agg(pl.col("c").sum())
        .unique(["z", "b"], keep="any")
    )
    _same_in_both_engines(r)
    r2 = (
        lf.group_by(pl.col("a").alias("z"), maintain_order=True)
        .agg(pl.col("b").sum())
        .unique("z", keep="any")
    )
    _same_in_both_engines(r2)

    # An unordered distinct keeps no order: sorting afterwards is still needed.
    d = lf.sort("a", "b").unique(["a"], maintain_order=False).sort("a")
    assert d.collect(engine="streaming")["a"].to_list() == [1, 2]
    d = (
        lf.select("a", "c")
        .sort("c", "a")
        .unique(["a", "c"], maintain_order=False)
        .sort("c", "a")
    )
    _same_in_both_engines(d, check_row_order=True)


@pytest.mark.parametrize(
    "predicate",
    [
        (pl.col("a") == 1) | (pl.col("c") == 1),
        ~(pl.col("a") == 1),
        (pl.col("a") == 1) | (pl.col("a") == 2),
    ],
)
def test_filters_without_a_constant(predicate: pl.Expr) -> None:
    lf = pl.LazyFrame({"a": [1, 2, 3, 1], "b": [4, 3, 2, 1], "c": [1, 1, 2, 2]})
    q = lf.filter(predicate).sort("a", "b")
    assert q.collect(engine="streaming")["a"].is_sorted()
    _same_in_both_engines(q, check_row_order=True)
    _same_in_both_engines(lf.filter(predicate).select("a").unique())
    _same_in_both_engines(lf.filter(predicate).sort("a", "b").unique("a", keep="first"))


def test_categorical_and_decimal_equality_constants() -> None:
    from decimal import Decimal

    lf = pl.LazyFrame(
        {
            "k": pl.Series(["x", "y", "x", "z"], dtype=pl.Categorical),
            "d": pl.Series([Decimal("1.50"), Decimal("2.00"), Decimal("1.50"), None]),
            "v": [3, 2, 1, 0],
        }
    )
    for constant, q in (
        ("k", lf.filter(pl.col("k") == "x")),
        ("d", lf.filter(pl.col("d") == Decimal("1.5"))),
    ):
        # The constant is kept: the sort on it is pruned.
        assert "SORT BY" not in q.sort(constant).explain()
        _same_in_both_engines(q.select("k", "d").unique())
        _same_in_both_engines(q.sort("k", "d", "v"), check_row_order=True)
        _same_in_both_engines(q.group_by("k", "d").agg(pl.col("v").sum()))


@pytest.mark.parametrize("lit", [0.0, float("nan")])
def test_float_equality_filter_constants(lit: float) -> None:
    lf = pl.LazyFrame(
        {
            "x": [0.0, -0.0, 1.0, float("nan"), -float("nan"), 0.0],
            "k": [1, 1, 1, 2, 2, 2],
            "v": range(6),
        }
    )
    f = lf.filter(pl.col("x") == lit)
    for q in (
        f.group_by("x", "k").agg(pl.col("v").sum()),
        f.unique(["x", "k"], keep="first", maintain_order=True),
        f.sort("x", "k", "v"),
        f.set_sorted("k").unique(["x", "k"], keep="first"),
    ):
        _same_in_both_engines(q, check_row_order=False)
    # The same groups as the unfiltered query restricted to the passing rows.
    expected = (
        lf.group_by("x", "k")
        .agg(pl.col("v").sum())
        .filter(pl.col("x") == lit)
        .sort("k")
    )
    got = f.group_by("x", "k").agg(pl.col("v").sum()).sort("k")
    assert_frame_equal(got.collect(engine="streaming"), expected.collect())


def test_unique_after_a_rolling_group_by_with_keys() -> None:
    q = (
        pl.LazyFrame({"g": [1, 1, 2, 2], "t": [1, 2, 1, 2], "v": [1, 2, 3, 4]})
        .sort("g", "t")
        .rolling("t", period="2i", group_by="g")
        .agg(pl.col("v").sum())
        .select("t")
        .unique()
    )
    assert "parted-unique" not in _physical_plan(q)
    _same_in_both_engines(q)
    assert q.collect(engine="streaming").height == 2


def _rolling_map_groups() -> pl.LazyFrame:
    return (
        pl.LazyFrame({"t": [1, 2, 3]})
        .rolling("t", period="2i")
        .map_groups(lambda df: pl.DataFrame({"t": [1, 2, 1]}), schema={"t": pl.Int64})
    )


def _dynamic_map_groups() -> pl.LazyFrame:
    return (
        pl.LazyFrame({"t": [1, 2, 3]})
        .group_by_dynamic("t", every="1i")
        .map_groups(lambda df: pl.DataFrame({"t": [1, 2, 1]}), schema={"t": pl.Int64})
    )


@pytest.mark.parametrize("make", [_rolling_map_groups, _dynamic_map_groups])
@pytest.mark.parametrize("engine", ["streaming", "in-memory"])
def test_map_groups_on_a_windowed_group_by_has_no_facts(
    make: Any, engine: EngineType
) -> None:
    lf = make()
    u = lf.unique("t")
    assert "parted-unique" not in _physical_plan(u)
    assert u.collect(engine=engine).height == 2
    g = lf.group_by("t").agg(pl.len())
    assert "sorted-group-by" not in _physical_plan(g)
    assert g.collect(engine=engine).sort("t").to_dict(as_series=False) == {
        "t": [1, 2],
        "len": [6, 3],
    }


def test_unique_on_object_keys_after_group_by() -> None:
    lf = (
        pl.LazyFrame({"k": pl.Series([1, 2, 1], dtype=pl.Object), "t": [0, 0, 0]})
        .group_by("k", "t", maintain_order=True)
        .agg(pl.len())
    )
    out = lf.unique(["k", "t"]).collect(engine="streaming")
    assert out.height == 2
    assert out.get_column("len").sort().to_list() == [1, 2]
