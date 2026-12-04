from __future__ import annotations

import os
import subprocess
import sys
from datetime import date
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import polars as pl
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from collections.abc import Sequence

    from polars._typing import PolarsDataType
    from tests.conftest import PlMonkeyPatch

KEY_DTYPES = ["int", "float", "str", "bool"]


def make_keys(
    rng: np.random.Generator, n: int, kind: str, num_groups: int
) -> pl.Series:
    """Random values of the given kind, to be used as key values."""
    if kind == "bool":
        values: list[Any] = [None, False, True][:num_groups]
    elif kind == "int":
        values = [None, *range(num_groups)]
    elif kind == "float":
        values = [None, *(i * 0.5 for i in range(num_groups))]
    else:
        values = [None, *(f"k{i:03d}" for i in range(num_groups))]
    dtype = {"bool": pl.Boolean, "int": pl.Int64, "float": pl.Float64, "str": pl.String}
    return pl.Series("k", values, dtype=dtype[kind]).sample(
        n, with_replacement=True, seed=int(rng.integers(1 << 30))
    )


def make_frame(
    seed: int, kind: str, n_keys: int, descending: bool, nulls_last: bool
) -> pl.DataFrame:
    """Rows sorted by the key(s); groups of one to a few dozen rows."""
    rng = np.random.default_rng(seed)
    n = 400
    cols = {}
    for i in range(n_keys):
        cols[f"k{i}"] = make_keys(rng, n, kind, 12 if i == 0 else 3)
    cols["i"] = pl.Series(
        [None if x % 7 == 0 else int(x) for x in rng.integers(-50, 50, n)],
        dtype=pl.Int64,
    )
    cols["f"] = pl.Series(
        [None if x < 0.15 else x * 10 - 3 for x in rng.random(n)], dtype=pl.Float64
    )
    cols["s"] = pl.Series(
        [None if x % 5 == 0 else f"s{x}" for x in rng.integers(0, 9, n)],
        dtype=pl.String,
    )
    cols["b"] = pl.Series(
        [None if x == 2 else bool(x) for x in rng.integers(0, 3, n)], dtype=pl.Boolean
    )
    cols["i8"] = pl.Series(rng.integers(-100, 100, n), dtype=pl.Int8)
    df = pl.DataFrame(cols)
    keys = [f"k{i}" for i in range(n_keys)]
    return df.sort(
        keys,
        descending=descending,
        nulls_last=nulls_last,
        maintain_order=True,
    )


# Aggregations that the sorted group-by evaluates with grouped reductions.
REDUCIBLE = [
    pl.col("i").sum().alias("i_sum"),
    pl.col("f").sum().alias("f_sum"),
    pl.col("i8").sum().alias("i8_sum"),
    pl.col("b").sum().alias("b_sum"),
    pl.col("i").min().alias("i_min"),
    pl.col("f").max().alias("f_max"),
    pl.col("s").min().alias("s_min"),
    pl.col("s").max().alias("s_max"),
    pl.col("b").max().alias("b_max"),
    pl.col("i").mean().alias("i_mean"),
    pl.col("f").mean().alias("f_mean"),
    pl.col("i").count().alias("i_count"),
    pl.col("s").count().alias("s_count"),
    pl.len(),
    pl.col("i").first().alias("i_first"),
    pl.col("s").last().alias("s_last"),
    pl.col("f").first().alias("f_first"),
    pl.col("i").drop_nulls().first().alias("i_first_nn"),
    pl.col("s").n_unique().alias("s_n_unique"),
    pl.col("i").n_unique().alias("i_n_unique"),
    pl.col("f").var().alias("f_var"),
    pl.col("i").std().alias("i_std"),
    pl.col("b").any().alias("b_any"),
    pl.col("b").all().alias("b_all"),
    pl.col("i").null_count().alias("i_null_count"),
    (pl.col("i") * 2 + 1).sum().alias("expr_sum"),
    (pl.col("i").sum() - pl.col("i").min()).alias("post_expr"),
]

# Aggregations that make the node fall back to evaluating expressions on the groups.
FALLBACK = [
    pl.col("i").median().alias("i_median"),
    pl.col("s").unique().sort().alias("s_unique_sorted"),
    pl.col("f").sort().first().alias("f_sorted_first"),
    pl.col("i").implode().alias("i_list"),
    pl.col("i").filter(pl.col("i") > 0).sum().alias("i_pos_sum"),
]


def collect_streaming(lf: pl.LazyFrame) -> pl.DataFrame:
    return lf.collect(engine="streaming")


def sorted_node_label(lf: pl.LazyFrame) -> str:
    dot = lf.show_graph(
        show=False, raw_output=True, plan_stage="physical", engine="streaming"
    )
    assert isinstance(dot, str)
    assert "sorted-group-by" in dot
    return dot


@pytest.mark.parametrize("kind", KEY_DTYPES)
@pytest.mark.parametrize("n_keys", [1, 2])
@pytest.mark.parametrize("morsel_size", [3, 64])
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("nulls_last", [False, True])
def test_sorted_group_by_matches_in_memory(
    kind: str,
    n_keys: int,
    morsel_size: int,
    descending: bool,
    nulls_last: bool,
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", str(morsel_size))
    seed = 100 * n_keys + morsel_size + KEY_DTYPES.index(kind) + 7 * nulls_last
    df = make_frame(seed, kind, n_keys, descending, nulls_last)
    keys = [f"k{i}" for i in range(n_keys)]
    assert df.height > 100

    hinted = df.lazy().set_sorted(keys, descending=descending, nulls_last=nulls_last)
    plain = df.lazy()
    for aggs in (REDUCIBLE, FALLBACK, REDUCIBLE[:6] + FALLBACK[:1]):
        expected = (
            plain.group_by(keys, maintain_order=True)
            .agg(aggs)
            .collect(engine="in-memory")
        )

        # Keys known sorted.
        q = hinted.group_by(keys, maintain_order=True).agg(aggs)
        assert ("reductions" in sorted_node_label(q)) == (aggs is REDUCIBLE)
        assert_frame_equal(collect_streaming(q), expected, check_exact=False)

        for k in (1, 3, 1000):
            q = hinted.group_by(keys, maintain_order=True).agg(aggs).head(k)
            assert_frame_equal(
                collect_streaming(q), expected.head(k), check_exact=False
            )

        # Forced: sorted by the data, not by a hint.
        plmonkeypatch.setenv("POLARS_FORCE_SORTED_GROUP_BY", "1")
        try:
            q = plain.group_by(keys).agg(aggs)
            sorted_node_label(q)
            assert_frame_equal(
                collect_streaming(q),
                expected,
                check_row_order=False,
                check_exact=False,
            )
        finally:
            plmonkeypatch.delenv("POLARS_FORCE_SORTED_GROUP_BY")


def test_sorted_group_by_uses_reductions() -> None:
    lf = (
        pl.LazyFrame({"k": [1, 1, 2], "v": [1, 2, 3]})
        .set_sorted("k")
        .group_by("k")
        .agg(pl.col("v").sum().alias("s"), pl.len())
    )
    assert "reductions" in sorted_node_label(lf)
    lf = (
        pl.LazyFrame({"k": [1, 1, 2], "v": [1, 2, 3]})
        .set_sorted("k")
        .group_by("k")
        .agg(pl.col("v").sum().alias("s"), pl.col("v").median().alias("m"))
    )
    assert "reductions" not in sorted_node_label(lf)


def test_sorted_group_by_group_spans_morsels(plmonkeypatch: PlMonkeyPatch) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "4")
    df = pl.DataFrame(
        {"k": [1] * 10 + [2] * 3 + [3] * 9 + [4], "v": list(range(23))}
    ).set_sorted("k")
    q = (
        df.lazy()
        .group_by("k", maintain_order=True)
        .agg(pl.col("v").sum().alias("s"), pl.col("v").first().alias("f"), pl.len())
    )
    assert_frame_equal(collect_streaming(q), q.collect(engine="in-memory"))
    assert_frame_equal(
        collect_streaming(q.slice(1, 2)), q.collect(engine="in-memory").slice(1, 2)
    )


@pytest.mark.parametrize("nulls_last", [False, True])
@pytest.mark.parametrize("descending", [False, True])
def test_sorted_group_by_nulls_last_groups_not_split(
    descending: bool, nulls_last: bool, plmonkeypatch: PlMonkeyPatch
) -> None:
    for morsel_size in (2, 3, 5, 7):
        plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", str(morsel_size))
        keys: list[int | None] = [i // 3 for i in range(30)]
        keys = keys[::-1] if descending else keys
        keys = [*keys, *[None] * 7] if nulls_last else [*[None] * 7, *keys]
        df = pl.DataFrame({"k": keys, "v": range(len(keys))})
        q = (
            df.lazy()
            .set_sorted("k", descending=descending, nulls_last=nulls_last)
            .group_by("k", maintain_order=True)
            .agg(pl.col("v").sum(), pl.len().alias("n"))
        )
        assert_frame_equal(collect_streaming(q), q.collect(engine="in-memory"))


def test_sorted_group_by_mixed_directions_flushes_progressively(
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    # The row-encoded key is only parted (not monotone) for mixed directions: the buffer
    # must still be flushed up to the last run while the input streams in.
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "16")
    rng = np.random.default_rng(3)
    n = 2000
    keys = ["a", "b", "c"]
    df = pl.DataFrame(
        {
            "a": pl.Series(rng.integers(0, 40, n)).replace(0, None),
            "b": pl.Series(rng.integers(0, 4, n)).replace(0, None),
            "c": pl.Series(rng.integers(0, 3, n)).replace(0, None),
            "v": pl.Series(rng.integers(0, 100, n)),
        }
    ).sort(keys, descending=[False, True, False], nulls_last=False, maintain_order=True)
    q = (
        df.lazy()
        .set_sorted(keys, descending=[False, True, False], nulls_last=False)
        .group_by(keys, maintain_order=True)
        .agg(pl.col("v").sum().alias("s"), pl.len())
    )
    assert "sorted-group-by" in sorted_node_label(q)
    expected = q.collect(engine="in-memory")
    assert_frame_equal(collect_streaming(q), expected)
    for k in (1, 5):
        assert_frame_equal(collect_streaming(q.head(k)), expected.head(k))

    batches = list(q.collect_batches(chunk_size=1))
    assert_frame_equal(pl.concat(batches), expected)
    assert len(batches) > 10


def _sorted_vs_memory(df: pl.DataFrame, aggs: list[pl.Expr], key: str = "k") -> None:
    q = df.lazy().set_sorted(key).group_by(key, maintain_order=True).agg(aggs)
    assert_frame_equal(
        collect_streaming(q), q.collect(engine="in-memory"), check_exact=False
    )


def test_sorted_group_by_dtypes(plmonkeypatch: PlMonkeyPatch) -> None:
    from datetime import date, timedelta
    from decimal import Decimal

    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "5")
    n = 40
    k = [i // 4 for i in range(n)]
    df = pl.DataFrame(
        {
            "k": k,
            "dec": pl.Series(
                [None if i % 6 == 0 else Decimal(f"{i}.25") for i in range(n)],
                dtype=pl.Decimal(10, 2),
            ),
            "i8": pl.Series([(i * 7) % 100 - 50 for i in range(n)], dtype=pl.Int8),
            "date": pl.Series(
                [None if i % 5 == 0 else date(2020, 1, 1 + i % 20) for i in range(n)]
            ),
            "dur": pl.Series(
                [None if i % 5 == 0 else timedelta(hours=i) for i in range(n)]
            ),
            "cat": pl.Series([f"c{i % 5}" for i in range(n)], dtype=pl.Categorical),
            "enum": pl.Series(
                [f"e{i % 3}" for i in range(n)], dtype=pl.Enum(["e2", "e0", "e1"])
            ),
            "struct": pl.Series(
                [None if i % 7 == 0 else {"a": i, "b": str(i)} for i in range(n)]
            ),
            "list": pl.Series([[i, i + 1] for i in range(n)]),
        }
    )
    aggs = [
        pl.col("dec").sum().alias("dec_sum"),
        pl.col("dec").mean().alias("dec_mean"),
        pl.col("dec").min().alias("dec_min"),
        pl.col("dec").max().alias("dec_max"),
        pl.col("dec").first().alias("dec_first"),
        pl.col("dec").last().alias("dec_last"),
        pl.col("i8").sum().alias("i8_sum"),
        pl.col("i8").mean().alias("i8_mean"),
        pl.col("i8").first().alias("i8_first"),
        pl.col("date").min().alias("date_min"),
        pl.col("date").max().alias("date_max"),
        pl.col("date").mean().alias("date_mean"),
        pl.col("date").first().alias("date_first"),
        pl.col("dur").mean().alias("dur_mean"),
        pl.col("dur").sum().alias("dur_sum"),
        pl.col("dur").min().alias("dur_min"),
        pl.col("cat").min().alias("cat_min"),
        pl.col("cat").max().alias("cat_max"),
        pl.col("cat").first().alias("cat_first"),
        pl.col("enum").min().alias("enum_min"),
        pl.col("enum").max().alias("enum_max"),
        pl.col("enum").last().alias("enum_last"),
        pl.col("struct").first().alias("struct_first"),
        pl.col("struct").last().alias("struct_last"),
        pl.col("list").first().alias("list_first"),
        pl.col("list").min().alias("list_min"),
        pl.col("struct").max().alias("struct_max"),
    ]
    for agg in aggs:
        _sorted_vs_memory(df, [agg])
    _sorted_vs_memory(df, aggs)


def test_sorted_group_by_literals(plmonkeypatch: PlMonkeyPatch) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "5")
    df = pl.DataFrame(
        {"k": [i // 4 for i in range(24)], "b": [(i * 5) % 11 for i in range(24)]}
    )
    for agg in [
        pl.lit(5).max_by("b").alias("x"),
        pl.lit(None).max_by("b").alias("x"),
        pl.lit(5).sum().alias("x"),
        pl.lit(5).min().alias("x"),
        pl.lit(5).first().alias("x"),
        pl.lit("a").max().alias("x"),
        pl.col("k").min_by("b").alias("x"),
        pl.col("k").max_by("b").alias("x"),
        pl.lit(5).count().alias("x"),
    ]:
        _sorted_vs_memory(df, [agg])


def test_sorted_group_by_min_max_by_and_nested(plmonkeypatch: PlMonkeyPatch) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "5")
    n = 36
    df = pl.DataFrame(
        {
            "k": [i // 4 for i in range(n)],
            "b": pl.Series([None if i % 9 == 0 else (i * 5) % 11 for i in range(n)]),
            "c": pl.Series([(i * 3) % 7 for i in range(n)]),
            "s": pl.Series([f"s{i}" for i in range(n)]),
            "st": pl.Series([{"a": (i * 5) % 11, "b": i} for i in range(n)]),
            "l": pl.Series([[(i * 5) % 11, i] for i in range(n)]),
        }
    )
    aggs = [
        pl.col("s").min_by("b").alias("s_min_by_b"),
        pl.col("c").max_by("b").alias("c_max_by_b"),
        pl.col("s").max_by("b").alias("s_max_by_b"),
        pl.col("c").min_by("b").alias("c_min_by_b"),
        pl.col("st").min().alias("st_min"),
        pl.col("st").max().alias("st_max"),
        pl.col("l").min().alias("l_min"),
        pl.col("l").max().alias("l_max"),
    ]
    for agg in aggs:
        _sorted_vs_memory(df, [agg])
    _sorted_vs_memory(df, aggs)


def test_sorted_group_by_unordered_implode(plmonkeypatch: PlMonkeyPatch) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "5")
    n = 36
    df = pl.DataFrame(
        {"k": [i // 6 for i in range(n)], "v": [(i * 5) % 7 for i in range(n)]}
    )
    q = (
        df.lazy()
        .set_sorted("k")
        .group_by("k", maintain_order=True)
        .agg(pl.col("v").unique().alias("u"), pl.col("v").n_unique().alias("n"))
    )
    out = collect_streaming(q)
    exp = q.collect(engine="in-memory")
    assert_frame_equal(
        out.with_columns(pl.col("u").list.sort()),
        exp.with_columns(pl.col("u").list.sort()),
    )
    assert out["n"].to_list() == exp["n"].to_list()


def _chunked(df: pl.DataFrame, size: int) -> pl.DataFrame:
    return pl.concat(
        [df.slice(i, size) for i in range(0, df.height, size)], rechunk=False
    )


def test_sorted_group_by_inputs_with_different_chunks(
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "1000")
    n = 60
    left = pl.DataFrame(
        {
            "k": [i // 7 for i in range(n)],
            "a": pl.Series([None if i % 8 == 0 else (i * 3) % 10 for i in range(n)]),
        }
    )
    right = pl.DataFrame(
        {
            "b": pl.Series([None if i % 9 == 0 else (i * 5) % 11 for i in range(n)]),
            "c": pl.Series([f"s{i}" for i in range(n)]),
        }
    )
    df = pl.concat([_chunked(left, 7), _chunked(right, 5)], how="horizontal")
    assert df["k"].n_chunks() != df["b"].n_chunks()
    _sorted_vs_memory(df, [pl.col("a").min_by("b").alias("x")])
    _sorted_vs_memory(
        df,
        [
            pl.col("a").min_by("b").alias("min_by"),
            pl.col("c").max_by("b").alias("max_by"),
            pl.col("c").first().alias("first"),
            pl.col("b").first().alias("b_first"),
            pl.col("a").last().alias("a_last"),
            pl.col("b").sum().alias("b_sum"),
        ],
    )


def test_sorted_group_by_item(plmonkeypatch: PlMonkeyPatch) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "1000")
    one = pl.DataFrame({"k": [1, 2, 3, 4], "v": [5, None, 7, 8]})
    q = (
        one.lazy()
        .set_sorted("k")
        .group_by("k", maintain_order=True)
        .agg(pl.col("v").item())
    )
    assert "reductions" in sorted_node_label(q)
    assert_frame_equal(collect_streaming(q), q.collect(engine="in-memory"))

    two = pl.DataFrame({"k": [1, 2, 2, 3], "v": [5, 6, 7, 8]})
    # The group of two rows is split over chunks of one row, over two morsels,
    # or is within one chunk.
    for chunked in (_chunked(two, 1), _chunked(two, 2), two):
        for morsel in ("1", "1000"):
            plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", morsel)
            q = (
                chunked.lazy()
                .set_sorted("k")
                .group_by("k", maintain_order=True)
                .agg(pl.col("v").item())
            )
            with pytest.raises(pl.exceptions.ComputeError, match="item"):
                collect_streaming(q)


# Run lengths around common chunk and morsel sizes (1000, 1024), with morsel boundaries
# cutting the runs at various offsets.
LAST_RUN_LENGTHS = [1, 1023, 1024, 1025, 5000, 5120, 5121]


def _runs_vs_memory(keys: Sequence[Any], dtype: pl.DataType | None = None) -> None:
    n = len(keys)
    df = pl.DataFrame({"k": pl.Series(keys, dtype=dtype), "v": range(n)})
    q = (
        df.lazy()
        .set_sorted("k")
        .group_by("k", maintain_order=True)
        .agg(pl.col("v").sum().alias("s"), pl.col("v").first().alias("f"), pl.len())
    )
    expected = q.collect(engine="in-memory")
    assert_frame_equal(collect_streaming(q), expected)
    assert_frame_equal(collect_streaming(q.slice(1, 2)), expected.slice(1, 2))
    assert_frame_equal(collect_streaming(q.head(1)), expected.head(1))


@pytest.mark.parametrize("morsel_size", [1000, 1024])
@pytest.mark.parametrize("last", LAST_RUN_LENGTHS)
def test_sorted_group_by_last_run_lengths(
    last: int, morsel_size: int, plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", str(morsel_size))
    # Morsel boundaries cut the last run, and the run before it, at various offsets.
    _runs_vs_memory([0] * 50 + [1] * last + [2] * 3 + [3] * last)


@pytest.mark.parametrize("last", [1023, 1025, 5000])
def test_sorted_group_by_last_run_covers_buffer(
    last: int, plmonkeypatch: PlMonkeyPatch
) -> None:
    # Only the first rows differ, so the scan reaches the start of the buffer.
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "1000")
    _runs_vs_memory([0] + [1] * last)
    _runs_vs_memory([None] + [1] * last)


@pytest.mark.parametrize("last", [1023, 1025, 5000])
def test_sorted_group_by_float_key_nan_and_signed_zero(
    last: int, plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "1000")
    nan = float("nan")
    zeros = [0.0 if i % 3 else -0.0 for i in range(last)]
    # Ascending, nulls first, NaN last; the last run is NaN, then mixed zeros.
    _runs_vs_memory([*[None] * 4, *[-1.5] * 7, *zeros, *[nan] * last])
    _runs_vs_memory([*[None] * 4, *[-1.5] * 7, *[nan] * 5, *zeros])
    _runs_vs_memory([None, None, -1.5, -0.0, 0.0, 0.0, -0.0, nan, nan])


@pytest.mark.parametrize("last", [1023, 1025, 5000])
def test_sorted_group_by_multi_key_with_null_rows(
    last: int, plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "1000")
    runs: list[tuple[int | None, int | None, int]] = [
        (0, 0, 5),
        (1, None, 3),
        (1, 2, last - 3),
        (None, 1, 3),
        (None, None, last),
    ]
    a = [x for ka, _, c in runs for x in [ka] * c]
    b = [x for _, kb, c in runs for x in [kb] * c]
    df = pl.DataFrame({"a": a, "b": b, "v": range(len(a))})
    q = (
        df.lazy()
        .set_sorted(["a", "b"])
        .group_by(["a", "b"], maintain_order=True)
        .agg(pl.col("v").sum().alias("s"), pl.len())
    )
    sorted_node_label(q)
    expected = q.collect(engine="in-memory")
    assert_frame_equal(collect_streaming(q), expected)
    assert_frame_equal(collect_streaming(q.head(2)), expected.head(2))


@pytest.mark.parametrize("morsel_size", [100, 1000])
def test_sorted_group_by_long_runs_larger_units(
    morsel_size: int, plmonkeypatch: PlMonkeyPatch
) -> None:
    # Runs around the block of rows after which a run is searched for its end (64), and
    # around the rows that the node collects before it hands them over (8 morsels).
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", str(morsel_size))
    lengths = [1, 63, 64, 65, 300, 2, 8 * morsel_size - 1, 8 * morsel_size, 70, 5, 4000]
    lengths += [1, 8 * morsel_size + 1, 129, 3 * morsel_size, 1]
    ids = np.repeat(np.arange(len(lengths)), lengths)
    df = pl.DataFrame(
        {
            "a": ids // 3,
            "b": pl.Series(ids % 3).cast(pl.String),
            "v": np.arange(len(ids)) % 11,
        }
    )
    for keys in (["a"], ["a", "b"]):
        q = (
            df.lazy()
            .set_sorted(keys)
            .group_by(keys, maintain_order=True)
            .agg(pl.col("v").sum().alias("s"), pl.col("v").first().alias("f"), pl.len())
        )
        sorted_node_label(q)
        expected = q.collect(engine="in-memory")
        assert_frame_equal(collect_streaming(q), expected)
        assert_frame_equal(collect_streaming(q.slice(2, 3)), expected.slice(2, 3))
        assert_frame_equal(collect_streaming(q.head(1)), expected.head(1))


# Runs of more than 128 rows (they are searched for their end), and one of 1 row.
GALLOP_RUNS = [300, 129, 500, 1, 700, 200]


def _gallop_frame(
    a_values: Sequence[Any], a_dtype: PolarsDataType, **extra: list[Any]
) -> pl.DataFrame:
    """One run of `GALLOP_RUNS` rows per value of `a_values`; key `b` per two runs."""
    a_runs = [a_values[i % len(a_values)] for i in range(len(GALLOP_RUNS))]
    a = [x for v, n in zip(a_runs, GALLOP_RUNS, strict=True) for x in [v] * n]
    b = [i // 2 for i, n in enumerate(GALLOP_RUNS) for _ in range(n)]
    return pl.DataFrame(
        {
            "a": pl.Series(a, dtype=a_dtype),
            "b": b,
            **extra,
            "v": [i % 13 for i in range(len(a))],
        }
    )


def _check_against_hash(
    df: pl.DataFrame,
    keys: Sequence[str | pl.Expr],
    hint: list[str],
    *,
    exact_label: bool = True,
) -> None:
    """The sorted group-by against the hash group-by without the hint."""
    aggs = [pl.col("v").sum().alias("s"), pl.len()]
    names = [k if isinstance(k, str) else k.meta.output_name() for k in keys]
    q = df.lazy().set_sorted(hint).group_by(keys, maintain_order=True).agg(aggs)
    if exact_label:
        sorted_node_label(q)
    expected = df.lazy().group_by(keys).agg(aggs).sort(names).collect()
    assert_frame_equal(collect_streaming(q).sort(names), expected)
    assert expected.height >= 1


NAN = float("nan")

GALLOP_KEYS = [
    # NaN, -NaN, 0.0 and -0.0 mixed within a run.
    ("float", [NAN, 1.5, -NAN, 0.0, None], pl.Float64),
    ("nullable", [None, 1, None, 2, None], pl.Int64),
    ("bool", [True, False, None], pl.Boolean),
    ("categorical", ["x", "y", None, "z"], pl.Categorical),
    ("enum", ["x", "y", None, "z"], pl.Enum(["x", "y", "z"])),
    (
        "decimal",
        [Decimal("1.50"), None, Decimal("-2.25"), Decimal("0.00")],
        pl.Decimal(10, 2),
    ),
    ("date", [date(2020, 1, 1), None, date(1999, 12, 31)], pl.Date),
]


@pytest.mark.parametrize(("kind", "values", "dtype"), GALLOP_KEYS)
def test_sorted_group_by_multi_key_gallop_dtypes(
    kind: str, values: list[object], dtype: pl.DataType, plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "100")
    df = _gallop_frame(values, dtype)
    if kind == "float":
        # Within a run the values of one class alternate: NaNs, zeros of both signs.
        a = df["a"].to_list()
        for i in range(len(a)):
            if a[i] is not None and a[i] != a[i]:
                a[i] = NAN if i % 2 else -NAN
            elif a[i] == 0.0:
                a[i] = 0.0 if i % 2 else -0.0
        df = df.with_columns(pl.Series("a", a, dtype=dtype))
    _check_against_hash(df, ["a", "b"], ["a", "b"])
    _check_against_hash(df, ["b", "a"], ["b", "a"])


def test_sorted_group_by_multi_key_gallop_parted_unsorted(
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "100")
    # Equal keys are contiguous, but their runs are in no order: the hint is not
    # true, yet the groups are right.
    order = [5, 2, 9, 0, 7, 3]
    df = _gallop_frame(order, pl.Int64)
    _check_against_hash(df, ["a", "b"], ["a", "b"])


def test_sorted_group_by_nested_keys_gallop(plmonkeypatch: PlMonkeyPatch) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "100")
    cat_lists = [["x", "y"], [], None, ["z", None], ["y"], ["x", "x"]]
    df = _gallop_frame(cat_lists, pl.List(pl.Categorical))
    for keys in (["a", "b"], ["a"], ["b", "a"]):
        _check_against_hash(df, keys, keys)
    enum_lists = [["x"], None, ["y", "x"], [], ["y"], ["x", "y"]]
    df = _gallop_frame(enum_lists, pl.List(pl.Enum(["x", "y"])))
    _check_against_hash(df, ["a", "b"], ["a", "b"])
    structs = [
        {"d": Decimal("1.50"), "c": "x"},
        {"d": None, "c": "y"},
        None,
        {"d": Decimal("-0.25"), "c": None},
        {"d": Decimal("1.50"), "c": "y"},
        {"d": None, "c": None},
    ]
    dtype = pl.Struct({"d": pl.Decimal(10, 2), "c": pl.Categorical})
    df = _gallop_frame(structs, dtype)
    for keys in (["a", "b"], ["a"]):
        _check_against_hash(df, keys, keys)
    # The keys come back as they went in.
    q = df.lazy().set_sorted(["a", "b"])
    q = q.group_by("a", "b", maintain_order=True).agg(pl.len())
    got = collect_streaming(q)
    assert got.schema == q.collect(engine="in-memory").schema
    assert got.schema["a"] == dtype


def test_sorted_group_by_literal_in_multi_key(plmonkeypatch: PlMonkeyPatch) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "100")
    df = _gallop_frame([1, 2, 3, 4, 5, 6], pl.Int64)
    # A literal as the last key.
    all_keys: tuple[list[str | pl.Expr], ...] = (
        ["a", "b", pl.lit("x").alias("c")],
        ["b", "a", pl.lit(1, dtype=pl.Int64).alias("c")],
        ["a", "b", pl.lit(None, dtype=pl.Int64).alias("c")],
    )
    for keys in all_keys:
        hint = [k for k in keys if isinstance(k, str)]
        _check_against_hash(df, keys, hint)


def test_sorted_group_by_set_sorted_lie_completes(
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "100")
    rng = np.random.default_rng(0)
    n = 3000
    df = pl.DataFrame(
        {
            "a": rng.integers(0, 5, n),
            "b": rng.integers(0, 3, n).astype(float),
            "c": pl.Series(rng.integers(0, 3, n)).cast(pl.String),
            "v": range(n),
        }
    )
    for keys in (["a"], ["a", "b"], ["b", "c"], ["a", "b", "c"]):
        q = df.lazy().set_sorted(keys[0]).group_by(keys).agg(pl.col("v").sum())
        out = collect_streaming(q)  # Wrong groups are fine, a panic is not.
        assert out.height >= 1
        # Long runs of the first key, the others not parted.
        q = df.sort("a").lazy().set_sorted("a").group_by(keys).agg(pl.col("v").sum())
        assert collect_streaming(q).height >= 1


@pytest.mark.parametrize(
    "dtype",
    [pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64],
)
def test_sorted_group_by_integer_sum_with_nulls(
    dtype: pl.DataType, plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "100")
    # Groups with no, some and all nulls; of 1 row, a few, and over a morsel.
    lengths = [1, 3, 70, 130, 1, 250, 5, 400]
    n = sum(lengths)
    v = [None if i % 3 == 0 or 200 < i < 240 else i % 100 for i in range(n)]
    df = pl.DataFrame(
        {
            "k": np.repeat(np.arange(len(lengths)), lengths),
            "v": pl.Series(v, dtype=dtype),
        }
    )
    for aggs in ([pl.col("v").sum()], [pl.col("v").sum().alias("s"), pl.len()]):
        q = df.lazy().set_sorted("k").group_by("k", maintain_order=True).agg(aggs)
        assert "reductions" in sorted_node_label(q)
        assert_frame_equal(collect_streaming(q), q.collect(engine="in-memory"))
        expected = q.collect(engine="in-memory")
        assert_frame_equal(collect_streaming(q.slice(1, 3)), expected.slice(1, 3))


def test_sorted_group_by_counts_are_evaluated_on_groups(
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "5")
    df = pl.DataFrame(
        {
            "k": [i // 4 for i in range(40)],
            "v": [None if i % 3 else i for i in range(40)],
        }
    )
    q = (
        df.lazy()
        .set_sorted("k")
        .group_by("k", maintain_order=True)
        .agg(pl.len(), pl.col("v").count().alias("c"), pl.col("v").len().alias("l"))
    )
    assert "reductions" not in sorted_node_label(q)
    assert_frame_equal(collect_streaming(q), q.collect(engine="in-memory"))


def _long_group_frame(lengths: Sequence[int]) -> pl.DataFrame:
    rng = np.random.default_rng(len(lengths))
    n = sum(lengths)
    return pl.DataFrame(
        {
            "k": np.repeat(np.arange(len(lengths)), lengths),
            "i": pl.Series(
                [None if x % 7 == 0 else int(x) for x in rng.integers(-50, 50, n)],
                dtype=pl.Int64,
            ),
            "f": pl.Series(
                [None if x < 0.15 else x * 10 - 3 for x in rng.random(n)],
                dtype=pl.Float64,
            ),
            "s": pl.Series(
                [None if x % 5 == 0 else f"s{x}" for x in rng.integers(0, 9, n)],
                dtype=pl.String,
            ),
            "b": pl.Series(
                [None if x == 2 else bool(x) for x in rng.integers(0, 3, n)],
                dtype=pl.Boolean,
            ),
            "i8": pl.Series(rng.integers(-100, 100, n), dtype=pl.Int8),
        }
    )


# Groups that are far longer than the rows the node waits for (8 morsels of 50 rows)
# and span many morsels: first, in the middle, last, and the only one.
LONG_GROUPS = [
    [6000, 3, 4000, 1, 7000],
    [3, 9000, 2],
    [500, 7000],
    [7000, 500],
    [9000],
]


@pytest.mark.parametrize("lengths", LONG_GROUPS)
def test_sorted_group_by_long_groups(
    lengths: list[int], plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "50")
    df = _long_group_frame(lengths)
    aggs = [
        *REDUCIBLE,
        pl.col("i").last().alias("i_last"),
        pl.col("s").first().alias("s_first"),
    ]
    plain = df.lazy().group_by("k", maintain_order=True).agg(aggs)
    q = df.lazy().set_sorted("k").group_by("k", maintain_order=True).agg(aggs)
    assert "reductions" in sorted_node_label(q)
    expected = plain.collect(engine="in-memory")
    assert_frame_equal(collect_streaming(q), expected, check_exact=False)
    assert_frame_equal(collect_streaming(plain), expected, check_exact=False)
    for offset, length in [(0, 1), (1, 2), (len(lengths) - 1, 1), (0, 100)]:
        assert_frame_equal(
            collect_streaming(q.slice(offset, length)),
            expected.slice(offset, length),
            check_exact=False,
        )


def test_sorted_group_by_item_over_batches(plmonkeypatch: PlMonkeyPatch) -> None:
    # A worker reuses its reductions for the next unit of groups: counts of the first
    # must not remain.
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "2")
    plmonkeypatch.setenv("POLARS_MAX_THREADS", "1")
    n = 200
    df = pl.DataFrame({"k": range(n), "v": [[i, i + 1] for i in range(n)]})
    q = (
        df.lazy()
        .set_sorted("k")
        .group_by("k", maintain_order=True)
        .agg(pl.col("v").item())
    )
    assert "reductions" in sorted_node_label(q)
    assert_frame_equal(collect_streaming(q), df)


def sorted_agg(df: pl.DataFrame, *aggs: pl.Expr) -> pl.DataFrame:
    q = df.lazy().set_sorted("k").group_by("k", maintain_order=True).agg(*aggs)
    assert "reductions" in sorted_node_label(q)
    return collect_streaming(q)


# Groups that cross the ends of the chunks of a unit of work must be reduced as one run,
# not as several runs that are combined: which rows share a morsel depends on the
# threads.
ONE_RUN_CASES = """
from decimal import Decimal
import polars as pl

def agg(df, *aggs):
    q = df.lazy().set_sorted("k").group_by("k", maintain_order=True).agg(*aggs)
    return q.collect(engine="streaming")

def layouts(df):
    # One chunk, and chunks cut inside the first group, as the user's input may be.
    yield df
    for cut in (1, 2):
        yield pl.concat([df.slice(0, cut), df.slice(cut)], rechunk=False)

# Float32: 2**24 + 1 rounds back to 2**24 if added one by one.
v = [2.0**24, 1.0, -(2.0**24)] + [0.0] * 125 + [5.0]
df = pl.DataFrame({"k": [0] * 128 + [1], "v": pl.Series(v, dtype=pl.Float32)})
for d in layouts(df):
    assert agg(d, pl.col("v").sum())["v"].to_list() == [1.0, 5.0]

m = 2.0**52
x = [1.0, 0.0, -1.0, 0.0]
df = pl.DataFrame(
    {"k": [0, 0, 0, 1], "v": [m + 1, m, m - 1, 0.0], "x": x, "y": [m + 1, m, m - 1, 0.0]}
)
for d in layouts(df):
    out = agg(
        d,
        pl.col("v").var().alias("var"),
        pl.col("v").std().alias("std"),
        pl.corr("x", "y").alias("corr"),
        pl.cov("x", "y").alias("cov"),
    )
    assert out["var"].to_list() == [1.0, None], out["var"].to_list()
    assert out["std"].to_list() == [1.0, None]
    assert out["corr"][0] == 1.0, out["corr"][0]
    assert out["cov"][0] == 1.0

a = 2**126
for vals, expected in [([-a, 1 - a, a], 1 - a), ([a, a, -a], a)]:
    df = pl.DataFrame(
        {
            "k": [0, 0, 0, 1],
            "v": pl.Series([Decimal(w) for w in vals] + [Decimal(0)], dtype=pl.Decimal(38, 0)),
        }
    )
    for d in layouts(df):
        assert agg(d, pl.col("v").sum())["v"].to_list() == [Decimal(expected), Decimal(0)]
"""


@pytest.mark.parametrize("threads", [4, 16])
def test_sorted_group_by_group_across_chunks_is_one_run(threads: int) -> None:
    env = {**os.environ, "POLARS_MAX_THREADS": str(threads)}
    out = subprocess.run(
        [sys.executable, "-c", ONE_RUN_CASES], env=env, capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr


def test_sorted_group_by_float16_sum() -> None:
    v = [1.0] * 4096 + [65504.0, 65504.0, -65504.0]
    df = pl.DataFrame({"k": [0] * 4096 + [1] * 3, "v": pl.Series(v, dtype=pl.Float16)})
    out = sorted_agg(df, pl.col("v").sum())
    assert out["v"].dtype == pl.Float16
    assert out["v"].to_list() == [4096.0, 65504.0]


def test_sorted_group_by_decimal_sum_true_overflow_raises() -> None:
    a = 2**126
    df = pl.DataFrame(
        {
            "k": [0, 0, 0, 1],
            "v": pl.Series([Decimal(a)] * 3 + [Decimal(0)], dtype=pl.Decimal(38, 0)),
        }
    )
    with pytest.raises(pl.exceptions.ComputeError, match="overflow"):
        sorted_agg(df, pl.col("v").sum())


def test_sorted_group_by_multi_key_int128() -> None:
    df = pl.DataFrame(
        {
            "a": pl.Series([-(2**100), -(2**100), 2**100, 2**100], dtype=pl.Int128),
            "b": [1, 1, 2, 3],
            "v": [1, 2, 3, 4],
        }
    )
    q = (
        df.lazy()
        .set_sorted("a")
        .group_by("a", "b", maintain_order=True)
        .agg(pl.col("v").sum())
    )
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))
    assert q.collect(engine="streaming")["v"].to_list() == [3, 3, 4]
