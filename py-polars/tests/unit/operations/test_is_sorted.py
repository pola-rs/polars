from __future__ import annotations

import math
from datetime import date
from typing import TYPE_CHECKING, Any

import hypothesis.strategies as st
import numpy as np
import pandas as pd
import pytest
from hypothesis import given

import polars as pl
from polars.testing import assert_series_equal
from polars.testing.parametric.strategies import dataframes, series

if TYPE_CHECKING:
    from collections.abc import Callable


def is_sorted_any(s: pl.Series) -> bool:
    return s.flags["SORTED_ASC"] or s.flags["SORTED_DESC"]


def is_not_sorted(s: pl.Series) -> bool:
    return not is_sorted_any(s)


def test_sorted_flag_14552() -> None:
    a = pl.DataFrame({"a": [2, 1, 3]})

    a = pl.concat([a, a], rechunk=False)
    assert not a.join(a, on="a", how="left")["a"].flags["SORTED_ASC"]


def test_sorted_flag_concat_15072() -> None:
    # Both all-null
    a = pl.Series("x", [None, None], dtype=pl.Int8)
    b = pl.Series("x", [None, None], dtype=pl.Int8)
    assert pl.concat((a, b)).flags["SORTED_ASC"]

    # left all-null, right 0 < null_count < len
    a = pl.Series("x", [None, None], dtype=pl.Int8)
    b = pl.Series("x", [1, 2, 1, None], dtype=pl.Int8)

    out = pl.concat((a, b.sort()))
    assert out.to_list() == [None, None, None, 1, 1, 2]
    assert out.flags["SORTED_ASC"]

    out = pl.concat((a, b.sort(descending=True)))
    assert out.to_list() == [None, None, None, 2, 1, 1]
    assert out.flags["SORTED_DESC"]

    out = pl.concat((a, b.sort(nulls_last=True)))
    assert out.to_list() == [None, None, 1, 1, 2, None]
    assert is_not_sorted(out)

    out = pl.concat((a, b.sort(nulls_last=True, descending=True)))
    assert out.to_list() == [None, None, 2, 1, 1, None]
    assert is_not_sorted(out)

    # left 0 < null_count < len, right all-null
    a = pl.Series("x", [1, 2, 1, None], dtype=pl.Int8)
    b = pl.Series("x", [None, None], dtype=pl.Int8)

    out = pl.concat((a.sort(), b))
    assert out.to_list() == [None, 1, 1, 2, None, None]
    assert is_not_sorted(out)

    out = pl.concat((a.sort(descending=True), b))
    assert out.to_list() == [None, 2, 1, 1, None, None]
    assert is_not_sorted(out)

    out = pl.concat((a.sort(nulls_last=True), b))
    assert out.to_list() == [1, 1, 2, None, None, None]
    assert out.flags["SORTED_ASC"]

    out = pl.concat((a.sort(nulls_last=True, descending=True), b))
    assert out.to_list() == [2, 1, 1, None, None, None]
    assert out.flags["SORTED_DESC"]

    # both 0 < null_count < len
    assert pl.concat(
        (
            pl.Series([None, 1]).set_sorted(),
            pl.Series([2]).set_sorted(),
        )
    ).flags["SORTED_ASC"]

    assert is_not_sorted(
        pl.concat(
            (
                pl.Series([None, 1]).set_sorted(),
                pl.Series([2, None]).set_sorted(),
            )
        )
    )

    assert pl.concat(
        (
            pl.Series([None, 2]).set_sorted(descending=True),
            pl.Series([1]).set_sorted(descending=True),
        )
    ).flags["SORTED_DESC"]

    assert is_not_sorted(
        pl.concat(
            (
                pl.Series([None, 2]).set_sorted(descending=True),
                pl.Series([1, None]).set_sorted(descending=True),
            )
        )
    )

    # Concat with empty series
    s = pl.Series([None, 1]).set_sorted()

    out = pl.concat((s.clear(), s))
    assert_series_equal(out, s)
    assert out.flags["SORTED_ASC"]

    out = pl.concat((s, s.clear()))
    assert_series_equal(out, s)
    assert out.flags["SORTED_ASC"]

    s = pl.Series([1, None]).set_sorted()

    out = pl.concat((s.clear(), s))
    assert_series_equal(out, s)
    assert out.flags["SORTED_ASC"]

    out = pl.concat((s, s.clear()))
    assert_series_equal(out, s)
    assert out.flags["SORTED_ASC"]


@pytest.mark.parametrize("unit_descending", [True, False])
def test_sorted_flag_concat_unit(unit_descending: bool) -> None:
    unit = pl.Series([1]).set_sorted(descending=unit_descending)

    a = unit
    b = pl.Series([2, 3]).set_sorted()

    out = pl.concat((a, b))
    assert out.to_list() == [1, 2, 3]
    assert out.flags["SORTED_ASC"]

    out = pl.concat((b, a))
    assert out.to_list() == [2, 3, 1]
    assert is_not_sorted(out)

    a = unit
    b = pl.Series([3, 2]).set_sorted(descending=True)

    out = pl.concat((a, b))
    assert out.to_list() == [1, 3, 2]
    assert is_not_sorted(out)

    out = pl.concat((b, a))
    assert out.to_list() == [3, 2, 1]
    assert out.flags["SORTED_DESC"]

    # unit with nulls first
    unit = pl.Series([None, 1]).set_sorted(descending=unit_descending)

    a = unit
    b = pl.Series([2, 3]).set_sorted()

    out = pl.concat((a, b))
    assert out.to_list() == [None, 1, 2, 3]
    assert out.flags["SORTED_ASC"]

    out = pl.concat((b, a))
    assert out.to_list() == [2, 3, None, 1]
    assert is_not_sorted(out)

    a = unit
    b = pl.Series([3, 2]).set_sorted(descending=True)

    out = pl.concat((a, b))
    assert out.to_list() == [None, 1, 3, 2]
    assert is_not_sorted(out)

    out = pl.concat((b, a))
    assert out.to_list() == [3, 2, None, 1]
    assert is_not_sorted(out)

    # unit with nulls last
    unit = pl.Series([1, None]).set_sorted(descending=unit_descending)

    a = unit
    b = pl.Series([2, 3]).set_sorted()

    out = pl.concat((a, b))
    assert out.to_list() == [1, None, 2, 3]
    assert is_not_sorted(out)

    out = pl.concat((b, a))
    assert out.to_list() == [2, 3, 1, None]
    assert is_not_sorted(out)

    a = unit
    b = pl.Series([3, 2]).set_sorted(descending=True)

    out = pl.concat((a, b))
    assert out.to_list() == [1, None, 3, 2]
    assert is_not_sorted(out)

    out = pl.concat((b, a))
    assert out.to_list() == [3, 2, 1, None]
    assert out.flags["SORTED_DESC"]


def test_sorted_flag_append_unflagged_unit_to_nulls() -> None:
    nulls = pl.Series([None, None], dtype=pl.Int32).set_sorted()
    unit = pl.Series([1], dtype=pl.Int32)

    out = nulls.clone()
    out.append(unit)
    assert out.to_list() == [None, None, 1]
    assert out.flags["SORTED_ASC"]

    out = unit.clone()
    out.append(nulls)
    assert out.to_list() == [1, None, None]
    assert out.flags["SORTED_ASC"]


def test_sorted_flag_null() -> None:
    assert pl.DataFrame({"x": [None] * 2})["x"].flags["SORTED_ASC"] is False


def test_sorted_update_flags_10327() -> None:
    assert pl.concat(
        [
            pl.Series("a", [1], dtype=pl.Int64).to_frame(),
            pl.Series("a", [], dtype=pl.Int64).to_frame(),
            pl.Series("a", [2], dtype=pl.Int64).to_frame(),
            pl.Series("a", [], dtype=pl.Int64).to_frame(),
        ]
    )["a"].to_list() == [1, 2]


def test_sorted_flag_unset_by_arithmetic_4937() -> None:
    df = pl.DataFrame(
        {
            "ts": [1, 1, 1, 0, 1],
            "price": [3.3, 3.0, 3.5, 3.6, 3.7],
            "mask": [1, 1, 1, 1, 0],
        }
    )

    assert df.sort("price").group_by("ts").agg(
        [
            (pl.col("price") * pl.col("mask")).max().alias("pmax"),
            (pl.col("price") * pl.col("mask")).min().alias("pmin"),
        ]
    ).sort("ts").to_dict(as_series=False) == {
        "ts": [0, 1],
        "pmax": [3.6, 3.5],
        "pmin": [3.6, 0.0],
    }


def test_unset_sorted_flag_after_extend() -> None:
    df1 = pl.DataFrame({"Add": [37, 41], "Batch": [48, 49]}).sort("Add")
    df2 = pl.DataFrame({"Add": [37], "Batch": [67]}).sort("Add")

    df1.extend(df2)
    assert not df1["Add"].flags["SORTED_ASC"]
    df = df1.group_by("Add").agg([pl.col("Batch").min()]).sort("Add")
    assert df["Add"].flags["SORTED_ASC"]
    assert df.to_dict(as_series=False) == {"Add": [37, 41], "Batch": [48, 49]}


def test_sorted_flag_partition_by() -> None:
    assert (
        pl.DataFrame({"one": [1, 2, 3], "two": ["a", "a", "b"]})
        .set_sorted("one")
        .partition_by("two", maintain_order=True)[0]["one"]
        .flags["SORTED_ASC"]
    )


@pytest.mark.parametrize("value", [1, "a", True])
def test_sorted_flag_singletons(value: Any) -> None:
    assert pl.DataFrame({"x": [value]})["x"].flags["SORTED_ASC"] is True


def test_series_is_sorted() -> None:
    assert not pl.Series([1, 2, 5, None, 2, None]).is_sorted()
    assert pl.Series([1, 2, 4, None, None]).is_sorted(nulls_last=True)
    assert pl.Series([None, None, 1, 2, 4]).is_sorted(nulls_last=False)
    assert not pl.Series([None, 1, None, 2, 4]).is_sorted()
    assert not pl.Series([None, 1, 2, 3, -1, 4]).is_sorted(nulls_last=False)
    assert not pl.Series([1, 2, 3, -1, 4, None, None]).is_sorted(nulls_last=True)
    assert not pl.Series([1, 2, 3, -1, 4]).is_sorted()
    assert pl.Series([1, 2, 3, 4]).is_sorted()
    assert pl.Series([5, 2, 1, 1, -1]).is_sorted(descending=True)
    assert pl.Series([None, None, 5, 2, 1, 1, -1]).is_sorted(
        descending=True, nulls_last=False
    )
    assert pl.Series([5, 2, 1, 1, -1, None, None]).is_sorted(
        descending=True, nulls_last=True
    )
    assert not pl.Series([5, None, 2, 1, 1, -1, None, None]).is_sorted(
        descending=True, nulls_last=True
    )
    assert not pl.Series([5, 2, 1, 10, 1, -1, None, None]).is_sorted(
        descending=True, nulls_last=True
    )


@pytest.mark.slow
@given(s=series(), descending=st.booleans(), nulls_last=st.booleans())
def test_series_is_sorted_parametric(
    s: pl.Series, descending: bool, nulls_last: bool
) -> None:
    s = s.sort(descending=descending, nulls_last=nulls_last)
    s = pl.Series(s.to_list(), dtype=s.dtype)  # Remove the sorted flags
    ## Non-null
    s_non_null = s.drop_nulls()
    assert s_non_null.is_sorted(descending=descending, nulls_last=nulls_last)
    assert s_non_null.is_sorted(descending=descending, nulls_last=not nulls_last)
    # Skip negative assertion if the series is trivially sorted.
    if s_non_null.n_unique() > 1:
        assert not s_non_null.is_sorted(
            descending=not descending, nulls_last=nulls_last
        )

    ## Single nullable value
    s_non_unique = s.replace(s_non_null.unique(), s.first())
    assert s_non_unique.is_sorted(descending=descending, nulls_last=nulls_last)
    assert s_non_unique.is_sorted(descending=not descending, nulls_last=nulls_last)
    # Skip negative assertion if the series is trivially sorted.
    if s_non_unique.len() > s_non_unique.null_count() > 0:
        assert not s_non_unique.is_sorted(
            descending=descending, nulls_last=not nulls_last
        )

    ## Full series
    assert s.is_sorted(descending=descending, nulls_last=nulls_last)
    # Skip negative assertions if the series is trivially sorted.
    if s_non_null.n_unique() > 1:
        assert not s.is_sorted(descending=not descending, nulls_last=nulls_last)

    s_single_value = s_non_unique.drop_nulls()
    assert s_single_value.is_sorted(descending=descending, nulls_last=nulls_last)
    assert s_single_value.is_sorted(descending=not descending, nulls_last=nulls_last)
    assert s_single_value.is_sorted(
        descending=not descending, nulls_last=not nulls_last
    )


@pytest.mark.slow
@given(data=st.data())
def test_dataframe_is_sorted_parametric(data: st.DataObject) -> None:
    n = data.draw(st.integers(min_value=1, max_value=10))
    descending = data.draw(st.lists(st.booleans(), min_size=n, max_size=n))
    nulls_last = data.draw(st.lists(st.booleans(), min_size=n, max_size=n))
    df = data.draw(
        dataframes(min_cols=n, max_cols=n, excluded_dtypes={pl.Int128, pl.UInt128})
    )
    df_sorted = df.sort(by=df.columns, descending=descending, nulls_last=nulls_last)
    assert df_sorted.is_sorted(
        by=df.columns, descending=descending, nulls_last=nulls_last
    )
    if not df.equals(df_sorted):
        assert not (
            df.is_sorted(by=df.columns, descending=descending, nulls_last=nulls_last)
        )


def test_sorted_flag() -> None:
    s = pl.arange(0, 7, eager=True)
    assert s.flags["SORTED_ASC"]
    assert s.reverse().flags["SORTED_DESC"]
    assert pl.Series([b"a"]).set_sorted().flags["SORTED_ASC"]
    assert (
        pl.Series([date(2020, 1, 1), date(2020, 1, 2)])
        .set_sorted()
        .cast(pl.Datetime)
        .flags["SORTED_ASC"]
    )

    # empty
    q = pl.LazyFrame(
        schema={
            "store_id": pl.UInt16,
            "item_id": pl.UInt32,
            "timestamp": pl.Datetime,
        }
    ).sort("timestamp")

    assert q.collect()["timestamp"].flags["SORTED_ASC"]

    # ensure we don't panic for these types
    # struct
    pl.Series([{"a": 1}]).set_sorted(descending=True)
    # list
    pl.Series([[{"a": 1}]]).set_sorted(descending=True)
    # object
    pl.Series([{"a": 1}], dtype=pl.Object).set_sorted(descending=True)


@pytest.mark.may_fail_cloud
def test_sorted_flag_after_joins() -> None:
    np.random.seed(1)
    dfa = pl.DataFrame(
        {
            "a": np.random.randint(0, 13, 20),
            "b": np.random.randint(0, 13, 20),
        }
    ).sort("a")

    dfb = pl.DataFrame(
        {
            "a": np.random.randint(0, 13, 10),
            "b": np.random.randint(0, 13, 10),
        }
    )

    dfapd = dfa.to_pandas()
    dfbpd = dfb.to_pandas()

    def test_with_pd(
        dfa: pd.DataFrame, dfb: pd.DataFrame, on: str, how: str, joined: pl.DataFrame
    ) -> None:
        a = (
            dfa.merge(
                dfb,
                on=on,
                how=how,  # type: ignore[arg-type]
                suffixes=("", "_right"),
            )
            .sort_values(["a", "b"])
            .reset_index(drop=True)
        )
        b = joined.sort(["a", "b"]).to_pandas()
        pd.testing.assert_frame_equal(a, b)

    joined = dfa.join(dfb, on="b", how="left", coalesce=True)
    assert joined["a"].flags["SORTED_ASC"]
    test_with_pd(dfapd, dfbpd, "b", "left", joined)

    joined = dfa.join(dfb, on="b", how="inner")
    assert joined["a"].flags["SORTED_ASC"]
    test_with_pd(dfapd, dfbpd, "b", "inner", joined)

    joined = dfa.join(dfb, on="b", how="semi")
    assert joined["a"].flags["SORTED_ASC"]
    joined = dfa.join(dfb, on="b", how="semi")
    assert joined["a"].flags["SORTED_ASC"]

    joined = dfb.join(dfa, on="b", how="left", coalesce=True)
    assert not joined["a"].flags["SORTED_ASC"]
    test_with_pd(dfbpd, dfapd, "b", "left", joined)

    joined = dfb.join(dfa, on="b", how="inner")
    if (joined["a"] != sorted(joined["a"])).any():
        assert not joined["a"].flags["SORTED_ASC"]

    joined = dfb.join(dfa, on="b", how="semi")
    if (joined["a"] != sorted(joined["a"])).any():
        assert not joined["a"].flags["SORTED_ASC"]

    joined = dfb.join(dfa, on="b", how="anti")
    if (joined["a"] != sorted(joined["a"])).any():
        assert not joined["a"].flags["SORTED_ASC"]


def test_sorted_flag_group_by_dynamic() -> None:
    df = pl.DataFrame({"ts": [date(2020, 1, 1), date(2020, 1, 2)], "val": [1, 2]})
    assert (
        (
            df.group_by_dynamic(pl.col("ts").set_sorted(), every="1d").agg(
                pl.col("val").sum()
            )
        )
        .to_series()
        .flags["SORTED_ASC"]
    )


def test_is_sorted_rle_id() -> None:
    assert pl.Series([12, 3345, 12, 3, 4, 4, 1, 12]).rle_id().flags["SORTED_ASC"]


@pytest.mark.may_fail_cloud
def test_is_sorted_chunked_select() -> None:
    df = pl.DataFrame({"a": np.ones(14)})

    assert (
        pl.concat([df, df, df], rechunk=False)
        .set_sorted("a")
        .select(pl.col("a").alias("b"))
    )["b"].flags["SORTED_ASC"]


def test_is_sorted_arithmetic_overflow_14106() -> None:
    s = pl.Series([0, 200], dtype=pl.UInt8).sort()
    assert not (s + 200).is_sorted()


def test_is_sorted_struct() -> None:
    s = pl.Series("a", [{"x": 3}, {"x": 1}, {"x": 2}]).sort()
    assert s.flags["SORTED_ASC"]
    assert not s.flags["SORTED_DESC"]

    s = s.sort(descending=True)
    assert s.flags["SORTED_DESC"]
    assert not s.flags["SORTED_ASC"]


def test_is_sorted_boolean_27034() -> None:
    s = pl.Series("a", [False, True]).sort()
    assert s.flags["SORTED_ASC"]
    assert not s.flags["SORTED_DESC"]

    s = pl.Series("a", [False, True]).sort(descending=True)
    assert s.flags["SORTED_DESC"]
    assert not s.flags["SORTED_ASC"]


def test_is_sorted_time() -> None:
    s = pl.Series("a", [0, 1]).sort().cast(pl.Time)
    assert s.flags["SORTED_ASC"]
    assert not s.flags["SORTED_DESC"]

    s = pl.Series("a", [1, 1]).sort(descending=True).cast(pl.Time)
    assert s.flags["SORTED_DESC"]
    assert not s.flags["SORTED_ASC"]


def test_is_sorted_boolean_long_all_false() -> None:
    s = pl.Series("all_false_monotone", [False] * 137)
    assert s.is_sorted()


def test_is_sorted_boolean_false_true_transition_descending_large() -> None:
    values = [False, False] + [True] * (137 - 2)
    assert not pl.Series(values).is_sorted(descending=True)


def test_is_sorted_boolean_singleton_short_circuit() -> None:
    s = pl.Series("b", [True])
    assert s.len() == 1
    assert s.dtype == pl.Boolean
    assert s.is_sorted()


def test_is_sorted_boolean_empty_ca_short_circuits() -> None:
    for descending in False, True:
        assert pl.Series([], dtype=pl.Boolean).is_sorted(descending=descending)
    assert pl.Series([False]).is_sorted()
    assert pl.Series([True]).is_sorted(descending=True)


def test_is_sorted_boolean_three_values_orders() -> None:
    s = pl.Series("boolean_test", [False, True, True])
    assert s.dtype == pl.Boolean
    assert s.len() == 3
    assert s.is_sorted()
    assert not s.is_sorted(descending=True)


def test_is_sorted_binary_asc_desc() -> None:
    s = pl.Series(
        "binary_test",
        [b"\x01", b"\x02\x02", b"\x03\x03\x03"],
        dtype=pl.Binary,
    )
    assert s.dtype == pl.Binary
    assert s.len() == 3
    assert s.is_sorted()
    assert not s.is_sorted(descending=True)


NESTED_VALUES = [
    pl.Series([[2, 1], None, [1, None], [1], [], [1, 5]], dtype=pl.List(pl.Int64)),
    pl.Series([[2, 1], None, [1, None], [1, 1], [1, 5]], dtype=pl.Array(pl.Int64, 2)),
    pl.Series([{"x": 2, "y": "a"}, None, {"x": 1, "y": None}, {"x": 1, "y": "b"}]),
    # Maps are ordered by their entries in order, so these two differ.
    pl.Series(
        [{"a": 1, "b": 2}, None, {"b": 2, "a": 1}, {}, {"a": None}, {"a": 1}],
        dtype=pl.Map(pl.String, pl.Int64),
    ),
]


@pytest.mark.parametrize("s", NESTED_VALUES, ids=lambda s: str(s.dtype))
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("nulls_last", [False, True])
def test_is_sorted_nested_matches_sort(
    s: pl.Series, descending: bool, nulls_last: bool
) -> None:
    sorted_s = s.sort(descending=descending, nulls_last=nulls_last)
    # Rebuild the values to drop the sorted flag, so `is_sorted` compares them.
    for values, expected in [(sorted_s, True), (sorted_s.reverse(), False)]:
        values = pl.Series(values.to_list(), dtype=s.dtype)
        assert not is_sorted_any(values)
        assert (
            values.is_sorted(descending=descending, nulls_last=nulls_last) is expected
        )
        result = pl.select(
            pl.lit(values).is_sorted(descending=None, nulls_last=nulls_last)
        ).item()
        assert result is expected


@pytest.mark.parametrize("s", NESTED_VALUES, ids=lambda s: str(s.dtype))
@pytest.mark.parametrize("descending", [None, False, True])
def test_is_sorted_nested_streaming_across_chunks(
    s: pl.Series, descending: bool | None
) -> None:
    # One value per chunk, so every comparison crosses a morsel boundary.
    sorted_s = s.drop_nulls().sort(descending=bool(descending))
    for values, expected in [
        (sorted_s, True),
        (sorted_s.reverse(), descending is None),
    ]:
        chunks = [pl.Series("a", [v], dtype=s.dtype) for v in values.to_list()]
        chunked = pl.concat(chunks, rechunk=False)
        assert chunked.n_chunks() == len(chunks)
        q = pl.LazyFrame({"a": chunked}).select(
            pl.col("a").is_sorted(descending=descending)
        )
        assert q.collect(engine="streaming").item() is expected


pl.register_extension_type("testing.is_sorted", pl.Extension)


@pytest.mark.parametrize(
    ("wrap", "row"),
    [
        (lambda dt: pl.Extension("testing.is_sorted", dt), lambda v: v),
        (lambda dt: pl.Extension("testing.is_sorted", pl.List(dt)), lambda v: [v]),
        (
            lambda dt: pl.Extension("testing.is_sorted", pl.Struct({"x": dt})),
            lambda v: {"x": v},
        ),
        (lambda dt: pl.List(pl.Extension("testing.is_sorted", dt)), lambda v: [v]),
    ],
    ids=["ext", "ext_list", "ext_struct", "list_ext"],
)
def test_is_sorted_extension_categorical(
    wrap: Callable[[pl.DataType], pl.DataType], row: Callable[[str], Any]
) -> None:
    cat = pl.Categorical(pl.Categories.random())
    # Assign the physical codes in reverse string order.
    codes = pl.Series(["c", "b", "a"], dtype=cat)
    assert codes.to_physical().to_list() == [0, 1, 2]

    s = pl.Series([row(v) for v in ["a", "b", "b", "c"]], dtype=wrap(cat))
    for values, descending in [(s, False), (s.reverse(), True)]:
        assert values.is_sorted(descending=descending)
        assert not values.is_sorted(descending=not descending)
        q = pl.LazyFrame({"a": values}).select(pl.col("a").is_sorted(descending=None))
        assert q.collect().item()


@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64])
@pytest.mark.parametrize(
    ("values", "descending"),
    [
        ([-math.inf, 1.0, math.inf], False),
        ([math.inf, 1.0, -math.inf], True),
        ([1.0, 5.0, math.nan], False),
        ([math.nan, 5.0, 1.0], True),
        ([math.nan, math.nan, math.nan], False),
        ([math.nan, math.nan, math.nan], True),
    ],
)
def test_is_sorted_float_multiple_chunks(
    values: list[float], descending: bool, dtype: pl.DataType
) -> None:
    single = pl.Series("a", values, dtype=dtype)
    assert single.n_chunks() == 1
    assert single.is_sorted(descending=descending)

    for split in range(1, len(values)):
        chunked = pl.concat(
            [
                pl.Series("a", values[:split], dtype=dtype),
                pl.Series("a", values[split:], dtype=dtype),
            ],
            rechunk=False,
        )
        assert chunked.n_chunks() == 2
        assert chunked.is_sorted(descending=descending)

    padded = pl.concat(
        [pl.Series("a", [0.0], dtype=dtype), pl.Series("a", values, dtype=dtype)],
        rechunk=False,
    ).filter(pl.Series([False] + [True] * len(values)))
    assert [len(c) for c in padded.get_chunks()] == [0, len(values)]
    assert padded.is_sorted(descending=descending)


def test_is_sorted_boolean_constant_with_sorted_flag() -> None:
    all_true = pl.Series("a", [True, True, True]).sort()
    assert all_true.flags["SORTED_ASC"]
    assert all_true.is_sorted()
    assert all_true.is_sorted(descending=True)

    all_false = pl.Series("a", [False, False, False]).sort(descending=True)
    assert all_false.flags["SORTED_DESC"]
    assert all_false.is_sorted()
    assert all_false.is_sorted(descending=True)

    with_nulls = pl.Series("a", [None, True, True]).sort()
    assert with_nulls.flags["SORTED_ASC"]
    assert with_nulls.is_sorted()
    assert with_nulls.is_sorted(descending=True)


@pytest.mark.xfail(
    reason="the sorted flag short-circuits `is_sorted` without checking null placement"
)
def test_is_sorted_flag_respects_null_placement() -> None:
    # `nulls_last = false` for the key column.
    nulls_last = pl.Series("a", [1, 2, None]).sort(nulls_last=True)
    assert nulls_last.flags["SORTED_ASC"]
    assert not nulls_last.is_sorted()
    assert nulls_last.is_sorted(nulls_last=True)

    desc_nulls_first = pl.Series("a", [1, 2, None]).sort(descending=True)
    assert desc_nulls_first.flags["SORTED_DESC"]
    assert desc_nulls_first.is_sorted(descending=True)
    assert not desc_nulls_first.is_sorted(descending=True, nulls_last=True)
