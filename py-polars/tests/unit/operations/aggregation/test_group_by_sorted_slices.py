from __future__ import annotations

import math
from decimal import Decimal
from itertools import pairwise
from typing import Any

import numpy as np
import pytest

import polars as pl
from polars.testing import assert_frame_equal

NUMERIC_AGGS = ["sum", "min", "max", "mean", "var", "std", "first", "last", "count"]


def _numeric_aggs() -> list[pl.Expr]:
    v = pl.col("v")
    aggs = [getattr(v, a)().alias(a) for a in NUMERIC_AGGS]
    for ddof in (0, 2):
        aggs += [v.var(ddof).alias(f"var{ddof}"), v.std(ddof).alias(f"std{ddof}")]
    return aggs


def _assert_flagged_matches_hash(
    df: pl.DataFrame, aggs: list[pl.Expr], rel_tol: float = 1e-9
) -> None:
    """A group-by on a key flagged sorted (slice groups) equals the hash group-by."""
    flagged = df.with_columns(pl.col("k").set_sorted())
    out_f = flagged.lazy().group_by("k").agg(aggs).collect(engine="in-memory")
    out_h = df.lazy().group_by("k").agg(aggs).collect(engine="in-memory")
    assert_frame_equal(out_f.sort("k"), out_h.sort("k"), rel_tol=rel_tol, abs_tol=1e-6)


def _keys(rng: np.random.Generator, pattern: str, n: int) -> np.ndarray:
    if pattern == "ones":
        sizes = np.ones(n, dtype=np.int64)
    elif pattern == "twos":
        sizes = np.full(n // 2, 2, dtype=np.int64)
    elif pattern == "many":
        sizes = np.full(max(n // 400, 1), 400, dtype=np.int64)
    else:  # mixed
        sizes = rng.integers(1, 70, size=n)
    return np.repeat(np.arange(len(sizes)), sizes)[:n]


@pytest.mark.parametrize(
    "dtype",
    [
        pl.Int8,
        pl.Int16,
        pl.Int32,
        pl.Int64,
        pl.UInt8,
        pl.UInt16,
        pl.UInt32,
        pl.UInt64,
        pl.Int128,
        pl.Float32,
        pl.Float64,
    ],
)
def test_group_by_sorted_flag_matches_hash(dtype: pl.DataType) -> None:
    rng = np.random.default_rng(0)
    rel_tol = 1e-3 if dtype == pl.Float32 else 1e-9
    # Int128 has no var/std in group_by; its sum/min/max/mean are covered.
    aggs = _numeric_aggs()
    if dtype == pl.Int128:
        aggs = [
            pl.col("v").sum().alias("sum"),
            pl.col("v").min().alias("min"),
            pl.col("v").max().alias("max"),
        ]
    for pattern in ("ones", "twos", "many", "mixed"):
        keys = _keys(rng, pattern, 1200)
        n = len(keys)
        vals: np.ndarray[Any, Any]
        if dtype.is_float():
            vals = rng.normal(0, 100, n)
            vals[rng.random(n) < 0.05] = np.nan
        else:
            vals = rng.integers(0, 120, n)
        for with_nulls in (False, True):
            s = pl.Series("v", vals).cast(dtype)
            if with_nulls:
                mask = pl.Series(rng.random(n) < 0.3)
                s = pl.select(pl.when(mask).then(None).otherwise(s)).to_series()
            _assert_flagged_matches_hash(
                pl.DataFrame({"k": keys, "v": s}), aggs, rel_tol
            )


def test_group_by_sorted_flag_decimal() -> None:
    rng = np.random.default_rng(1)
    keys = _keys(rng, "mixed", 500)
    vals = [Decimal(int(x)) / 100 for x in rng.integers(0, 10_000, len(keys))]
    vals[::7] = [None] * len(vals[::7])  # type: ignore[list-item]
    df = pl.DataFrame({"k": keys, "v": pl.Series(vals, dtype=pl.Decimal(10, 2))})
    aggs = [
        pl.col("v").sum().alias("sum"),
        pl.col("v").min().alias("min"),
        pl.col("v").max().alias("max"),
    ]
    _assert_flagged_matches_hash(df, aggs)


def test_group_by_sorted_flag_temporal() -> None:
    rng = np.random.default_rng(2)
    keys = _keys(rng, "mixed", 500)
    days = rng.integers(0, 20_000, len(keys)).tolist()
    days[::5] = [None] * len(days[::5])
    aggs = [
        pl.col("v").min().alias("min"),
        pl.col("v").max().alias("max"),
        pl.col("v").mean().alias("mean"),
    ]
    dates = pl.Series("v", days, dtype=pl.Int32).cast(pl.Date)
    _assert_flagged_matches_hash(pl.DataFrame({"k": keys, "v": dates}), aggs)
    durs = pl.Series("v", days, dtype=pl.Int64).cast(pl.Duration("us"))
    _assert_flagged_matches_hash(pl.DataFrame({"k": keys, "v": durs}), aggs)


@pytest.mark.parametrize("dtype", [pl.Int64, pl.Float64])
def test_group_by_sorted_flag_all_null_group(dtype: pl.DataType) -> None:
    df = pl.DataFrame(
        {
            "k": [0, 0, 0, 1, 1, 1, 2],
            "v": pl.Series([None, None, None, 1, None, 3, None], dtype=dtype),
        }
    ).with_columns(pl.col("k").set_sorted())
    out = (
        df.lazy()
        .group_by("k")
        .agg(
            pl.col("v").sum().alias("sum"),
            pl.col("v").min().alias("min"),
            pl.col("v").max().alias("max"),
            pl.col("v").mean().alias("mean"),
            pl.col("v").var().alias("var"),
        )
        .collect(engine="in-memory")
        .sort("k")
    )
    assert out["sum"].to_list() == [0, 4, 0]
    assert out["min"].to_list() == [None, 1, None]
    assert out["max"].to_list() == [None, 3, None]
    assert out["mean"].to_list() == [None, 2.0, None]
    assert out["var"].to_list() == [None, 2.0, None]


@pytest.mark.parametrize("with_nulls", [False, True])
@pytest.mark.parametrize("dtype", [pl.Float64, pl.Int64, pl.Int128])
def test_over_sorted_flag_multi_chunk(dtype: pl.DataType, with_nulls: bool) -> None:
    """`over` does not rechunk, so slice groups can cross chunk boundaries."""
    rng = np.random.default_rng(3)
    # A group of 12 rows (48..60) spans four chunks, two of them shorter than it.
    sizes = [48, 12, *rng.integers(1, 70, size=20).tolist()]
    keys = np.repeat(np.arange(len(sizes)), sizes)[:300]
    n = len(keys)
    raw = rng.integers(-1000, 1000, n)
    cuts = [0, 50, 52, 53, 60, 137, 137, 200, n]
    chunks = []
    for ci, (a, b) in enumerate(pairwise(cuts)):
        vals = raw[a:b].tolist()
        # Nulls in even chunks; odd chunks are forced all-valid (no validity).
        if with_nulls and ci % 2 == 0 and b > a:
            vals = [None if (k % 3 == 0) else x for k, x in enumerate(vals)]
        s = pl.Series("v", vals, pl.Int64).cast(dtype)
        if dtype.is_float():
            s = s * 0.37
        chunks.append(pl.DataFrame({"k": keys[a:b], "v": s}))
    df = pl.concat(chunks, rechunk=False)
    base = df.rechunk()
    assert df.n_chunks() > 3
    flagged = df.with_columns(pl.col("k").set_sorted())
    aggs = ["sum", "min", "max"]
    if dtype != pl.Int128:
        aggs += ["mean", "var", "std"]
    exprs = [getattr(pl.col("v"), a)().over("k").alias(a) for a in aggs]
    out_f = flagged.lazy().select(exprs).collect(engine="in-memory")
    out_h = base.lazy().select(exprs).collect(engine="in-memory")
    assert_frame_equal(out_f, out_h, rel_tol=1e-9, abs_tol=1e-9)


def _arg_vals(dtype: pl.DataType, n: int, rng: np.random.Generator) -> pl.Series:
    # Few distinct values, so that groups have ties.
    s = pl.Series("v", rng.integers(0, 7, n), pl.Int64).cast(dtype)
    if dtype.is_float():
        nan = pl.lit(float("nan"), dtype=dtype)
        s = pl.select(pl.when(pl.Series(rng.random(n) < 0.15)).then(nan).otherwise(s))[
            "literal"
        ].alias("v")
    return s


@pytest.mark.parametrize(
    "dtype", [pl.Int8, pl.UInt16, pl.Int64, pl.Int128, pl.Float32, pl.Float64]
)
def test_group_by_sorted_flag_arg_min_max(dtype: pl.DataType) -> None:
    rng = np.random.default_rng(4)
    aggs = [
        pl.col("v").arg_min().alias("arg_min"),
        pl.col("v").arg_max().alias("arg_max"),
    ]
    for pattern in ("ones", "twos", "mixed"):
        keys = _keys(rng, pattern, 600)
        n = len(keys)
        s = _arg_vals(dtype, n, rng)
        for null_rate in (0.0, 0.4, 0.9):
            mask = pl.Series(rng.random(n) < null_rate)
            sn = pl.select(pl.when(mask).then(None).otherwise(s))["literal"].alias("v")
            _assert_flagged_matches_hash(pl.DataFrame({"k": keys, "v": sn}), aggs)


@pytest.mark.parametrize("dtype", [pl.Int64, pl.Float64])
def test_group_by_sorted_flag_arg_min_max_special_groups(dtype: pl.DataType) -> None:
    nan = float("nan")
    vals: list[float | None] = [
        # all null, all NaN (floats), leading nulls, ties, NaN with nulls, single values
        *[None, None, None],
        *[nan, nan, nan],
        *[None, 2, 2, 1, 1],
        *[nan, None, 5, nan, 5],
        *[nan, None, None],
        *[7],
        *[None],
        *[nan],
    ]
    sizes = [3, 3, 5, 5, 3, 1, 1, 1]
    if not dtype.is_float():
        vals = [None if v is None or v != v else v for v in vals]
    df = pl.DataFrame(
        {
            "k": np.repeat(np.arange(len(sizes)), sizes),
            "v": pl.Series(vals, dtype=dtype),
        }
    )
    aggs = [
        pl.col("v").arg_min().alias("arg_min"),
        pl.col("v").arg_max().alias("arg_max"),
    ]
    _assert_flagged_matches_hash(df, aggs)


@pytest.mark.parametrize("with_nulls", [False, True])
@pytest.mark.parametrize("dtype", [pl.Float64, pl.Int64])
def test_over_sorted_flag_multi_chunk_arg_min_max(
    dtype: pl.DataType, with_nulls: bool
) -> None:
    rng = np.random.default_rng(5)
    sizes = [48, 12, *rng.integers(1, 70, size=20).tolist()]
    keys = np.repeat(np.arange(len(sizes)), sizes)[:300]
    n = len(keys)
    s = _arg_vals(dtype, n, rng)
    if with_nulls:
        s = pl.select(pl.when(pl.Series(rng.random(n) < 0.3)).then(None).otherwise(s))[
            "literal"
        ].alias("v")
    cuts = [0, 50, 52, 53, 60, 137, 137, 200, n]
    df = pl.concat(
        [
            pl.DataFrame({"k": keys[a:b], "v": s.slice(a, b - a)})
            for a, b in pairwise(cuts)
        ],
        rechunk=False,
    )
    assert df.n_chunks() > 3
    exprs = [
        pl.col("v").arg_min().over("k").alias("arg_min"),
        pl.col("v").arg_max().over("k").alias("arg_max"),
    ]
    out_f = (
        df.with_columns(pl.col("k").set_sorted())
        .lazy()
        .select(exprs)
        .collect(engine="in-memory")
    )
    out_h = df.rechunk().lazy().select(exprs).collect(engine="in-memory")
    assert_frame_equal(out_f, out_h)


def _chunked(keys: np.ndarray, vals: pl.Series, cuts: list[int]) -> pl.DataFrame:
    df = pl.concat(
        [
            pl.DataFrame({"k": keys[a:b], "v": vals.slice(a, b - a)})
            for a, b in pairwise(cuts)
        ],
        rechunk=False,
    )
    assert df.n_chunks() == len(cuts) - 1
    return df


def _assert_multi_chunk_matches_hash(df: pl.DataFrame, aggs: list[str]) -> None:
    """Slice groups over several chunks equal the hash path (`over`, `group_by`)."""
    flagged = df.with_columns(pl.col("k").set_sorted())
    base = df.rechunk()
    exprs = [getattr(pl.col("v"), a)().alias(a) for a in aggs]
    over = [e.over("k") for e in exprs]
    out_f = flagged.lazy().select(over).collect(engine="in-memory")
    out_h = base.lazy().select(over).collect(engine="in-memory")
    assert_frame_equal(out_f, out_h, rel_tol=1e-6, abs_tol=1e-6)
    out_f = flagged.lazy().group_by("k").agg(exprs).collect(engine="in-memory")
    out_h = base.lazy().group_by("k").agg(exprs).collect(engine="in-memory")
    assert_frame_equal(out_f.sort("k"), out_h.sort("k"), rel_tol=1e-6, abs_tol=1e-6)


@pytest.mark.parametrize("dtype", [pl.Int64, pl.Float64, pl.Float32, pl.Float16])
def test_group_by_sorted_flag_crossing_groups_random(dtype: pl.DataType) -> None:
    """Groups over 3+ chunks; validity on some chunks; all-null and all-NaN parts."""
    aggs = ["arg_min", "arg_max", "sum", "min", "max", "mean"]
    if dtype != pl.Float16:
        aggs += ["var", "std"]
    rng = np.random.default_rng(6)
    for _ in range(12):
        sizes = rng.integers(1, 40, size=5)
        keys = np.repeat(np.arange(len(sizes)), sizes)
        n = len(keys)
        cuts = sorted({0, n, *rng.integers(1, n, size=8).tolist()})
        # Few distinct values, so that there are ties across chunk boundaries.
        raw = rng.integers(0, 5, n).astype(np.float64)
        for a, b in pairwise(cuts):
            kind = rng.integers(0, 5)
            if kind == 0:  # all-NaN part
                raw[a:b] = np.nan
            elif kind == 1:  # some NaN
                raw[a:b] = np.where(rng.random(b - a) < 0.4, np.nan, raw[a:b])
        if not dtype.is_float():
            raw = np.nan_to_num(raw)
        valid = np.ones(n, dtype=bool)
        for a, b in pairwise(cuts):
            kind = rng.integers(0, 4)
            if kind == 0:  # all-null part
                valid[a:b] = False
            elif kind == 1:  # nulls in this part only
                valid[a:b] = rng.random(b - a) > 0.4
        v = pl.Series("v", raw).cast(dtype)
        v = pl.select(pl.when(pl.Series(valid)).then(v).otherwise(None)).to_series()
        _assert_multi_chunk_matches_hash(_chunked(keys, v.alias("v"), cuts), aggs)


@pytest.mark.parametrize("dtype", [pl.Int64, pl.Float64, pl.Float16])
def test_group_by_sorted_flag_crossing_group_ties_and_specials(
    dtype: pl.DataType,
) -> None:
    nan = float("nan")
    # One group over 6 chunks: nulls, an all-null part, an all-NaN part, and the min and
    # max repeated across chunk boundaries (the earliest position must win).
    parts: list[list[float | None]] = [
        [None, 3, 1],
        [None, None],
        [nan, nan],
        [1, 3, 2],
        [3],
        [1, nan, 3],
    ]
    if not dtype.is_float():
        parts = [[None if v is None or v != v else v for v in p] for p in parts]
    flat = [v for p in parts for v in p]
    cuts = [0]
    for p in parts:
        cuts.append(cuts[-1] + len(p))
    keys = np.zeros(len(flat), dtype=np.int64)
    df = _chunked(keys, pl.Series("v", flat, dtype), cuts)
    flagged = df.with_columns(pl.col("k").set_sorted())
    out = (
        flagged.lazy()
        .group_by("k")
        .agg(pl.col("v").arg_min().alias("lo"), pl.col("v").arg_max().alias("hi"))
        .collect(engine="in-memory")
    )
    # First 1 is at row 2, first 3 at row 1 (ties in later chunks lose).
    assert out.row(0) == (0, 2, 1)
    _assert_multi_chunk_matches_hash(df, ["arg_min", "arg_max"])
    if dtype != pl.Float16:
        _assert_multi_chunk_matches_hash(
            df, ["sum", "min", "max", "mean", "var", "std"]
        )
    # A group of only null and NaN parts.
    only: list[list[float | None]] = [[None, None], [nan, nan], [nan], [None]]
    if not dtype.is_float():
        only = [[None] * len(p) for p in only]
    flat = [v for p in only for v in p]
    cuts = [0]
    for p in only:
        cuts.append(cuts[-1] + len(p))
    df = _chunked(
        np.zeros(len(flat), dtype=np.int64), pl.Series("v", flat, dtype), cuts
    )
    _assert_multi_chunk_matches_hash(df, ["arg_min", "arg_max"])
    if dtype != pl.Float16:
        _assert_multi_chunk_matches_hash(
            df, ["sum", "min", "max", "mean", "var", "std"]
        )


@pytest.mark.parametrize("dtype", [pl.Float64, pl.Float32])
@pytest.mark.parametrize("zeros", [(0.0, -0.0), (-0.0, 0.0)])
def test_over_sorted_flag_signed_zero_min_max_across_chunks(
    dtype: pl.DataType, zeros: tuple[float, float]
) -> None:
    a, b = zeros
    vals = pl.Series("v", [a, 5.0, 5.0, b, 5.0, a], dtype=dtype)
    cuts = [0, 2, 4, 6]
    df = _chunked(np.zeros(6, dtype=np.int64), vals, cuts)
    flagged = df.with_columns(pl.col("k").set_sorted())
    for agg in ("min", "max"):
        # Negated values make the zeros the max, resp. the min.
        e = (pl.col("v") if agg == "min" else -pl.col("v")).alias("v")
        e = getattr(e, agg)().over("k")
        out_f = flagged.lazy().select(e).collect(engine="in-memory")["v"]
        out_h = df.rechunk().lazy().select(e).collect(engine="in-memory")["v"]
        assert out_f.to_list() == out_h.to_list()
        assert [math.copysign(1, x) for x in out_f] == [
            math.copysign(1, x) for x in out_h
        ]


def test_rolling_sliced_aggregations_on_all_nulls() -> None:
    df = pl.DataFrame(
        {"i": range(64), "v": pl.Series([None] * 64, dtype=pl.Int64)}
    ).set_sorted("i")
    half = pl.col("v").slice(0, pl.len() // 2)
    result = (
        df.lazy()
        .rolling("i", period="64i")
        .agg(
            half.sum().alias("sum"),
            half.mean().alias("mean"),
            half.min().alias("min"),
            half.max().alias("max"),
            half.var().alias("var"),
            half.arg_min().alias("arg_min"),
            half.arg_max().alias("arg_max"),
        )
        .collect(engine="in-memory")
    )
    assert result["sum"].to_list() == [0] * 64
    for name in ("mean", "min", "max", "var", "arg_min", "arg_max"):
        assert result[name].null_count() == 64


def test_rolling_near_full_slices_exclude_all_valid_values() -> None:
    n = 64
    df = pl.DataFrame(
        {
            "i": [1] * n,
            "head": [1, *[None] * (n - 1)],
            "tail": [*[None] * (n - 1), 2],
            "both": [1, *[None] * (n - 2), 2],
        }
    ).set_sorted("i")
    slices = (
        pl.col("head").slice(1, pl.len() - 1),
        pl.col("tail").slice(0, pl.len() - 1),
        pl.col("both").slice(1, pl.len() - 2),
    )
    aggs = ("sum", "mean", "min", "max", "var", "arg_min", "arg_max")
    result = (
        df.lazy()
        .rolling("i", period="1i")
        .agg(getattr(s, agg)().name.suffix(f"_{agg}") for s in slices for agg in aggs)
        .collect(engine="in-memory")
    )
    for col in ("head", "tail", "both"):
        assert result[f"{col}_sum"].to_list() == [0] * n
        for agg in aggs[1:]:
            assert result[f"{col}_{agg}"].null_count() == n


def test_rolling_masked_variance_and_scalar_extrema() -> None:
    # Keep more than two 128-value blocks of valid floats after slicing.
    n = 787
    floats = [None if j % 3 != 2 else 1e12 + (j % 31) * 0.01 for j in range(n)]
    integers: list[int | None] = [None] * n
    integers[0], integers[4], integers[130], integers[-1] = 100, -5, 7, 100
    df = pl.DataFrame(
        {"i": [1] * n, "v": floats, "w": pl.Series(integers, dtype=pl.Int128)}
    ).set_sorted("i")
    v = pl.col("v").slice(1, pl.len() - 2)
    w = pl.col("w").slice(1, pl.len() - 2)
    result = (
        df.lazy()
        .rolling("i", period="1i")
        .agg(v.var(ddof=0), w.min().alias("min"), w.max().alias("max"))
        .collect(engine="in-memory")
    )
    expected = pl.Series(floats[1:-1]).drop_nulls().var(ddof=0)
    assert result["v"].to_list() == [expected] * n
    assert result["min"].to_list() == [-5] * n
    assert result["max"].to_list() == [7] * n


def test_over_groups_crossing_all_null_chunks() -> None:
    keys = np.repeat([0, 1], [11, 2])
    values = pl.Series(
        "v", [None, None, None, None, 5, -1, None, None, None, 5, 7, None, None]
    )
    df = _chunked(keys, values, [0, 3, 7, 9, 11, 13]).set_sorted("k")
    assert df["v"].n_chunks() == 5
    expected = {
        "sum": 16,
        "mean": 4,
        "min": -1,
        "max": 7,
        "var": 12,
        "arg_min": 5,
        "arg_max": 10,
    }
    result = (
        df.lazy()
        .select(
            [getattr(pl.col("v"), name)().over("k").alias(name) for name in expected]
        )
        .collect(engine="in-memory")
    )
    for name, value in expected.items():
        assert (
            result[name].to_list() == [value] * 11 + [0 if name == "sum" else None] * 2
        )


def test_rolling_sliced_max_of_sorted_floats_skips_nans() -> None:
    df = pl.DataFrame(
        {"i": range(12), "v": [None, -2.0, 0.0] + [math.nan] * 9}
    ).with_columns(pl.col("i").set_sorted(), pl.col("v").set_sorted())
    assert df["v"].flags["SORTED_ASC"]
    result = (
        df.lazy()
        .rolling("i", period="12i")
        .agg(pl.col("v").slice(0, pl.len() // 2).max())
        .collect(engine="in-memory")
    )
    assert result["v"].to_list() == [None, None, None, -2.0, -2.0, *[0.0] * 7]
