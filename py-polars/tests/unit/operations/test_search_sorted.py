from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pytest

import polars as pl
from polars.testing import assert_frame_equal, assert_series_equal

if TYPE_CHECKING:
    from collections.abc import Callable

    from polars._typing import SearchSortedSide


def test_search_sorted() -> None:
    for seed in [1, 2, 3]:
        np.random.seed(seed)
        arr = np.sort(np.random.randn(10) * 100)
        s = pl.Series(arr)

        for v in range(int(np.min(arr)), int(np.max(arr)), 20):
            assert np.searchsorted(arr, v) == s.search_sorted(v)

    a = pl.Series([1, 2, 3])
    b = pl.Series([1, 2, 2, -1])
    assert a.search_sorted(b).to_list() == [0, 1, 1, 0]
    b = pl.Series([1, 2, 2, None, 3])
    assert a.search_sorted(b).to_list() == [0, 1, 1, 0, 2]

    a = pl.Series(["b", "b", "d", "d"])
    b = pl.Series(["a", "b", "c", "d", "e"])
    assert a.search_sorted(b, side="left").to_list() == [0, 0, 2, 2, 4]
    assert a.search_sorted(b, side="right").to_list() == [0, 2, 2, 4, 4]

    a = pl.Series([1, 1, 4, 4])
    b = pl.Series([0, 1, 2, 4, 5])
    assert a.search_sorted(b, side="left").to_list() == [0, 0, 2, 2, 4]
    assert a.search_sorted(b, side="right").to_list() == [0, 2, 2, 4, 4]

    a = pl.Series([1, 1, 4, 4], dtype=pl.Decimal(3))
    b = pl.Series([0, 1, 2, 4, 5], dtype=pl.Decimal(3))
    assert a.search_sorted(b, side="left").to_list() == [0, 0, 2, 2, 4]
    assert a.search_sorted(b, side="right").to_list() == [0, 2, 2, 4, 4]


@pytest.mark.parametrize("descending", [False, True])
def test_search_sorted_descending_order(descending: bool) -> None:
    values = sorted([2, 3, 4, 5], reverse=descending)
    series = pl.Series(values)
    df = pl.DataFrame({"series": series}).lazy()
    for value in values:
        expected_index = values.index(value)
        assert series.search_sorted(value, descending=descending) == expected_index
        assert df.select(
            pl.col("series").search_sorted(value, descending=descending)
        ).collect().get_column("series").to_list() == [expected_index]


def test_search_sorted_multichunk() -> None:
    for seed in [1, 2, 3]:
        np.random.seed(seed)
        arr = np.sort(np.random.randn(10) * 100)
        q = len(arr) // 4
        a, b, c, d = map(
            pl.Series, (arr[:q], arr[q : 2 * q], arr[2 * q : 3 * q], arr[3 * q :])
        )
        s = pl.concat([a, b, c, d], rechunk=False)
        assert s.n_chunks() == 4

        for v in range(int(np.min(arr)), int(np.max(arr)), 20):
            assert np.searchsorted(arr, v) == s.search_sorted(v)

    a = pl.concat(
        [
            pl.Series([None, None, None], dtype=pl.Int64),
            pl.Series([None, 1, 1, 2, 3]),
            pl.Series([4, 4, 5, 6, 7, 8, 8]),
        ],
        rechunk=False,
    )
    assert a.n_chunks() == 3
    b = pl.Series([-10, 0, 1, 2, 3, 4, 5, 6, 7, 8, 10, None])
    left_ref = pl.Series(
        [4, 4, 4, 6, 7, 8, 10, 11, 12, 13, 15, 0], dtype=pl.get_index_type()
    )
    right_ref = pl.Series(
        [4, 4, 6, 7, 8, 10, 11, 12, 13, 15, 15, 4], dtype=pl.get_index_type()
    )
    assert_series_equal(a.search_sorted(b, side="left"), left_ref)
    assert_series_equal(a.search_sorted(b, side="right"), right_ref)


def test_search_sorted_right_nulls() -> None:
    a = pl.Series([1, 2, None, None])
    assert a.search_sorted(None, side="left") == 2
    assert a.search_sorted(None, side="right") == 4


def test_raise_literal_numeric_search_sorted_18096() -> None:
    df = pl.DataFrame({"foo": [1, 4, 7], "bar": [2, 3, 5]})

    with pytest.raises(pl.exceptions.InvalidOperationError):
        df.with_columns(idx=pl.col("foo").search_sorted("bar"))


def test_search_sorted_list_ambiguous_22058() -> None:
    with pytest.raises(pl.exceptions.InvalidOperationError):
        pl.Series([1, 2, 3]).search_sorted([1, 2])  # type: ignore[call-overload]

    with pytest.raises(pl.exceptions.InvalidOperationError):
        pl.DataFrame({"a": [1, 2, 3]}).select(pl.col("a").search_sorted([1, 2]))


@pytest.mark.parametrize("wrap", [pl.concat_list, pl.struct])
@pytest.mark.parametrize("nulls_last", [False, True])
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("side", ["left", "right"])
def test_search_sorted_nested_nulls(
    wrap: Any, nulls_last: bool, descending: bool, side: SearchSortedSide
) -> None:
    # A nested value orders as the integer it wraps, nulls included.
    ints = pl.Series("a", [2, None, 1, 3, 2, None]).sort(
        descending=descending, nulls_last=nulls_last
    )
    values = pl.Series("a", [0, 1, 2, 3, 4, None])

    def nest(s: pl.Series) -> pl.Series:
        a = pl.col("a")
        return s.to_frame().select(pl.when(a.is_not_null()).then(wrap(a))).to_series()

    assert_series_equal(
        nest(ints).search_sorted(nest(values), side, descending=descending),
        ints.search_sorted(values, side, descending=descending),
    )


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("side", ["any", "left", "right"])
def test_search_sorted_needle_blocks(
    descending: bool, side: Literal["any", "left", "right"]
) -> None:
    # Sorted and shuffled runs of needles, with nulls and NaN, past the parallel
    # threshold. A haystack in two chunks takes the per-needle search, which
    # serves as the reference.
    rng = np.random.default_rng(0)
    hay = np.concatenate(
        [rng.integers(-50, 50, 1000).astype(float), [np.nan] * 5, [-0.0, 0.0]]
    )
    haystack = pl.Series(hay).sort(descending=descending)
    # One chunk without nulls takes the slice search.
    assert haystack.n_chunks() == 1
    assert not haystack.has_nulls()
    split = pl.concat([haystack[:500], haystack[500:]], rechunk=False)
    assert split.n_chunks() == 2

    block = 1 << 12
    n = 16 * block + 17
    vals = rng.integers(-60, 60, n).astype(float)
    vals[rng.random(n) < 0.05] = np.nan
    for run in [slice(0, 5 * block), slice(11 * block, n)]:
        vals[run] = np.sort(vals[run])
        if descending:
            vals[run] = vals[run][::-1]
    needles = pl.Series(vals).set(pl.Series(rng.random(n) < 0.02), None)
    assert needles.n_chunks() == 1

    result = haystack.search_sorted(needles, side=side, descending=descending)
    expected = split.search_sorted(needles, side=side, descending=descending)
    assert_series_equal(result, expected)


def test_search_sorted_scalar_needle_is_scalar() -> None:
    # `u` is sorted within each group, `s` over the whole frame.
    lf = pl.LazyFrame(
        {"g": [1, 1, 1, 2, 2, 2], "u": [1, 3, 5, 2, 4, 6], "s": [1, 2, 3, 4, 5, 6]}
    )
    u = pl.col("u")
    idx = pl.get_index_type()

    q = lf.group_by("g", maintain_order=True).agg(
        lit=u.search_sorted(4), agg=u.search_sorted(u.max())
    )
    expected = pl.DataFrame(
        {"g": [1, 2], "lit": [2, 1], "agg": [2, 2]},
        schema_overrides={"lit": idx, "agg": idx},
    )
    assert q.collect_schema() == expected.schema
    assert_frame_equal(q.collect(), expected)

    q = lf.select(
        over=u.search_sorted(4).over("g"), broadcast=pl.col("s").search_sorted(4)
    )
    expected = pl.DataFrame(
        {"over": [2, 2, 2, 1, 1, 1], "broadcast": [3] * 6},
        schema={"over": idx, "broadcast": idx},
    )
    assert q.collect_schema() == expected.schema
    assert_frame_equal(q.collect(), expected)


def test_search_sorted_non_scalar_needle_per_group() -> None:
    lf = pl.LazyFrame(
        {"g": [1, 1, 1, 2, 2, 2], "u": [1, 3, 5, 2, 4, 6], "v": [0, 3, 9, 9, 0, 4]}
    )
    u = pl.col("u")
    idx = pl.get_index_type()

    q = lf.group_by("g", maintain_order=True).agg(
        column=u.search_sorted(pl.col("v")),
        series=u.search_sorted(pl.Series([2, 4])),
        one_row=u.search_sorted(pl.Series([4])),
    )
    expected = pl.DataFrame(
        {
            "g": [1, 2],
            "column": [[0, 1, 3], [3, 0, 1]],
            "series": [[1, 2], [0, 1]],
            "one_row": [[2], [1]],
        },
        schema_overrides={c: pl.List(idx) for c in ["column", "series", "one_row"]},
    )
    assert q.collect_schema() == expected.schema
    assert_frame_equal(q.collect(), expected)


pl.register_extension_type("testing.search_sorted", pl.Extension)


@pytest.mark.parametrize(
    ("storage", "values"),
    [
        (pl.String, ["a", "a", "b", "b"]),
        (pl.Boolean, [False, False, True, True]),
        (pl.Binary, [b"a", b"a", b"b", b"b"]),
        (pl.Int8, [1, 1, 2, 2]),
        (pl.List(pl.Int8), [[1], [1], [2], [2]]),
    ],
)
def test_search_sorted_extension(storage: pl.DataType, values: list[Any]) -> None:
    dtype = pl.Extension("testing.search_sorted", storage)
    s = pl.Series("a", values, dtype=storage).ext.to(dtype)
    assert s.search_sorted(s.tail(1)).to_list() == [2]
    assert s.search_sorted(s.head(1), side="right").to_list() == [2]

    # The streaming group-by on a sorted key searches the key column.
    q = pl.LazyFrame({"a": s, "b": [0, 1, 2, 3]}).set_sorted("a")
    out = q.group_by("a", maintain_order=True).agg(pl.col.b.last()).collect()
    assert_frame_equal(out, pl.DataFrame({"a": s.gather([1, 3]), "b": [1, 3]}))


@pytest.mark.parametrize(
    ("wrap", "row"),
    [
        (pl.List, lambda v: [v]),
        (lambda dt: pl.Array(dt, 1), lambda v: [v]),
        (lambda dt: pl.Struct({"x": dt}), lambda v: {"x": v}),
        (lambda dt: pl.List(pl.List(dt)), lambda v: [[v]]),
        (lambda dt: pl.List(pl.Struct({"x": dt})), lambda v: [{"x": v}]),
        (lambda dt: pl.Extension("testing.search_sorted", dt), lambda v: v),
        (
            lambda dt: pl.Extension("testing.search_sorted", pl.List(dt)),
            lambda v: [v],
        ),
        (
            lambda dt: pl.List(pl.Extension("testing.search_sorted", dt)),
            lambda v: [v],
        ),
    ],
    ids=[
        "list",
        "array",
        "struct",
        "list_list",
        "list_struct",
        "ext",
        "ext_list",
        "list_ext",
    ],
)
@pytest.mark.parametrize("descending", [False, True])
def test_search_sorted_wrapped_categorical_31552(
    wrap: Callable[[pl.DataType], pl.DataType],
    row: Callable[[str], Any],
    descending: bool,
) -> None:
    cat = pl.Categorical(pl.Categories.random())
    # Assign the physical codes in reverse string order.
    codes = pl.Series(["c", "b", "a"], dtype=cat)
    assert codes.to_physical().to_list() == [0, 1, 2]

    values = sorted(["a", "b", "b", "c"], reverse=descending)
    s = pl.Series([row(v) for v in values], dtype=wrap(cat))
    assert s.is_sorted(descending=descending)
    out = s.search_sorted(s.reverse(), side="left", descending=descending)
    assert out.to_list() == [3, 1, 1, 0]
