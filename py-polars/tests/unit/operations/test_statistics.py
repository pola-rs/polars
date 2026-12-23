from __future__ import annotations

import math
from datetime import date, timedelta
from typing import TYPE_CHECKING

import pytest
from hypothesis import given

import polars as pl
from polars.testing import assert_frame_equal, assert_series_equal
from polars.testing.parametric import series

if TYPE_CHECKING:
    from polars._typing import CorrelationMethod, EngineType


def test_corr() -> None:
    df = pl.DataFrame({"a": [1, 2, 3]})
    result = df.corr()
    expected = pl.DataFrame({"a": [1.0]})
    assert_frame_equal(result, expected)

    df = pl.DataFrame(
        {
            "a": [1, 2, 4],
            "b": [-1, 23, 8],
        }
    )
    result = df.corr(label="")
    expected = pl.DataFrame(
        {
            "": ["a", "b"],
            "a": [1.0, 0.18898223650461357],
            "b": [0.1889822365046136, 1.0],
        }
    )
    assert_frame_equal(result, expected)


def test_corr_nan() -> None:
    df = pl.DataFrame({"a": [1.0, 1.0], "b": [1.0, 2.0]})
    assert str(df.select(pl.corr("a", "b"))[0, 0]) == "nan"


def test_median_quantile_duration() -> None:
    df = pl.DataFrame({"A": [timedelta(days=0), timedelta(days=1)]})

    result = df.select(pl.col("A").median())
    expected = pl.DataFrame({"A": [timedelta(seconds=43200)]})
    assert_frame_equal(result, expected)

    result = df.select(pl.col("A").quantile(0.5, interpolation="linear"))
    expected = pl.DataFrame({"A": [timedelta(seconds=43200)]})
    assert_frame_equal(result, expected)


def test_correlation_cast_supertype() -> None:
    df = pl.DataFrame({"a": [1, 8, 3], "b": [4.0, 5.0, 2.0]})
    df = df.with_columns(pl.col("b"))
    assert_frame_equal(
        df.select(pl.corr("a", "b")), pl.DataFrame({"a": [0.5447047794019219]})
    )


def test_cov_corr_f32_type() -> None:
    df = pl.DataFrame({"a": [1, 8, 3], "b": [4, 5, 2]}).select(
        pl.all().cast(pl.Float32)
    )
    assert df.select(pl.cov("a", "b")).dtypes == [pl.Float32]
    assert df.select(pl.corr("a", "b")).dtypes == [pl.Float32]


@pytest.mark.parametrize(
    "expr",
    [
        pl.cov("a", "b"),
        pl.cov("b", "a"),
        pl.corr("a", "b"),
        pl.corr("b", "a"),
        pl.corr("a", "b", method="spearman"),
        pl.corr("b", "a", method="spearman"),
    ],
)
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_cov_corr_mixed_float_schema(expr: pl.Expr, engine: EngineType) -> None:
    lf = pl.LazyFrame(
        {
            "g": [1, 1, 2, 2],
            "a": pl.Series([1.0, 2.0, 3.0, 5.0], dtype=pl.Float32),
            "b": [2.0, 1.0, 4.0, 7.0],
        }
    )
    for q in (lf.select(expr), lf.group_by("g").agg(expr)):
        assert q.collect_schema().dtypes()[-1] == pl.Float64
        assert q.collect(engine=engine).dtypes[-1] == pl.Float64


def test_cov(fruits_cars: pl.DataFrame) -> None:
    ldf = fruits_cars.lazy()
    for cov_ab in (pl.cov(pl.col("A"), pl.col("B")), pl.cov("A", "B")):
        assert_series_equal(
            ldf.select(cov_ab).collect().to_series(),
            pl.Series("A", [-2.5], pl.Float64()),
        )


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_cov_one_row(engine: EngineType) -> None:
    lf = pl.LazyFrame({"g": [1, 2, 2], "a": [1.0, 2.0, 3.0], "b": [1.0, 3.0, 2.0]})
    out = (
        lf.group_by("g")
        .agg(
            pl.cov("a", "b", ddof=1).alias("samp"),
            pl.cov("a", "b", ddof=0).alias("pop"),
        )
        .sort("g")
        .collect(engine=engine)
    )
    expected = pl.DataFrame({"g": [1, 2], "samp": [None, -0.5], "pop": [0.0, -0.25]})
    assert_frame_equal(out, expected)
    out = lf.head(1).select(pl.cov("a", "b", ddof=1)).collect(engine=engine)
    assert out.item() is None


@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_corr_no_complete_pair(method: CorrelationMethod) -> None:
    lf = pl.LazyFrame(
        {"g": [1, 1, 2, 2], "a": [1.0, 2.0, 3.0, 4.0], "b": [None, None, 1.0, 5.0]}
    )
    corr = pl.corr("a", "b", method=method)
    out = lf.group_by("g").agg(corr).sort("g").collect()
    assert_series_equal(out["a"], pl.Series("a", [None, 1.0]))
    out = lf.filter(pl.col.g == 1).select(corr).collect()
    assert out.item() is None
    out = lf.head(0).select(corr).collect()
    assert out.item() is None


def test_corr_broadcast_no_complete_pair() -> None:
    lf = pl.LazyFrame(
        {"a": [1.0, 2.0], "b": [None, None]}, schema_overrides={"b": pl.Float64}
    )
    out = lf.select(
        null_lit=pl.corr("a", pl.lit(None, pl.Float64)),
        all_null=pl.corr("b", pl.lit(1.0)),
        constant=pl.corr("a", pl.lit(1.0)),
    ).collect()
    assert out.row(0)[:2] == (None, None)
    assert math.isnan(out["constant"].item())


def test_std(fruits_cars: pl.DataFrame) -> None:
    res = fruits_cars.lazy().std().collect()
    assert res["A"][0] == pytest.approx(1.5811388300841898)


def test_var(fruits_cars: pl.DataFrame) -> None:
    res = fruits_cars.lazy().var().collect()
    assert res["A"][0] == pytest.approx(2.5)


def test_max(fruits_cars: pl.DataFrame) -> None:
    assert fruits_cars.lazy().max().collect()["A"][0] == 5
    assert fruits_cars.select(pl.col("A").max())["A"][0] == 5


def test_min(fruits_cars: pl.DataFrame) -> None:
    assert fruits_cars.lazy().min().collect()["A"][0] == 1
    assert fruits_cars.select(pl.col("A").min())["A"][0] == 1


def test_median(fruits_cars: pl.DataFrame) -> None:
    assert fruits_cars.lazy().median().collect()["A"][0] == 3
    assert fruits_cars.select(pl.col("A").median())["A"][0] == 3


def test_quantile(fruits_cars: pl.DataFrame) -> None:
    assert fruits_cars.lazy().quantile(0.25, "nearest").collect()["A"][0] == 2
    assert fruits_cars.select(pl.col("A").quantile(0.25, "nearest"))["A"][0] == 2

    assert fruits_cars.lazy().quantile(0.24, "lower").collect()["A"][0] == 1
    assert fruits_cars.select(pl.col("A").quantile(0.24, "lower"))["A"][0] == 1

    assert fruits_cars.lazy().quantile(0.26, "higher").collect()["A"][0] == 3
    assert fruits_cars.select(pl.col("A").quantile(0.26, "higher"))["A"][0] == 3

    assert fruits_cars.lazy().quantile(0.24, "midpoint").collect()["A"][0] == 1.5
    assert fruits_cars.select(pl.col("A").quantile(0.24, "midpoint"))["A"][0] == 1.5

    assert fruits_cars.lazy().quantile(0.24, "linear").collect()["A"][0] == 1.96
    assert fruits_cars.select(pl.col("A").quantile(0.24, "linear"))["A"][0] == 1.96


def test_quantile_list_schema_29030() -> None:
    lf = pl.LazyFrame({"a": [1.0, 2.0, 3.0]})

    # list of quantiles -> List(Float64), schema must match the materialized result
    q_list = lf.select(pl.col("a").quantile([0.1, 0.5, 0.9]))
    assert q_list.collect_schema() == q_list.collect().schema
    assert q_list.collect_schema()["a"] == pl.List(pl.Float64)

    # single quantile -> plain Float64, must not regress
    q_scalar = lf.select(pl.col("a").quantile(0.5))
    assert q_scalar.collect_schema() == q_scalar.collect().schema
    assert q_scalar.collect_schema()["a"] == pl.Float64

    # a single-element list is still list-shaped output, not scalar
    q_single_elem_list = lf.select(pl.col("a").quantile([0.5]))
    assert q_single_elem_list.collect_schema() == q_single_elem_list.collect().schema
    assert q_single_elem_list.collect_schema()["a"] == pl.List(pl.Float64)

    # empty list of quantiles -> List(Float64) with an empty list per row
    q_empty_list = lf.select(pl.col("a").quantile([]))
    assert q_empty_list.collect_schema() == q_empty_list.collect().schema
    assert q_empty_list.collect_schema()["a"] == pl.List(pl.Float64)


@pytest.mark.parametrize(
    ("values", "quantile_input", "expected_dtype"),
    [
        ([1, 2, 3], [0.25, 0.75], pl.List(pl.Float64)),
        ([1, 2, 3], 0.5, pl.Float64),
        (
            [date(2020, 1, 1), date(2020, 6, 1), date(2021, 1, 1)],
            [0.25, 0.75],
            pl.List(pl.Datetime("us")),
        ),
        (
            [timedelta(days=1), timedelta(days=2), timedelta(days=3)],
            [0.25, 0.75],
            pl.List(pl.Duration("us")),
        ),
    ],
)
def test_quantile_schema_dtypes_29030(
    values: list[object],
    quantile_input: float | list[float],
    expected_dtype: pl.DataType,
) -> None:
    # moment_dtype()'s per-dtype mapping (numeric -> Float64, Date -> Datetime,
    # Duration preserved, ...) must still apply correctly when the result is
    # wrapped in List for a list of quantiles.
    lf = pl.LazyFrame({"a": values})
    q = lf.select(pl.col("a").quantile(quantile_input))
    assert q.collect_schema() == q.collect().schema
    assert q.collect_schema()["a"] == expected_dtype


def test_count() -> None:
    lf = pl.LazyFrame(
        {
            "nulls": [None, None, None],
            "one_null_str": ["one", None, "three"],
            "one_null_float": [1.0, 2.0, None],
            "no_nulls_int": [1, 2, 3],
        }
    )
    df = lf.collect()

    lf_result = lf.count()
    df_result = df.count()

    expected = pl.LazyFrame(
        {
            "nulls": [0],
            "one_null_str": [2],
            "one_null_float": [2],
            "no_nulls_int": [3],
        },
    ).cast(pl.get_index_type())
    assert_frame_equal(lf_result, expected)
    assert_frame_equal(df_result, expected.collect())


def test_kurtosis_same_vals() -> None:
    df = pl.DataFrame({"a": [1.0042855193121334] * 11})
    assert_frame_equal(
        df.select(pl.col("a").kurtosis()), pl.select(a=pl.lit(float("nan")))
    )


def test_correlation_shape_mismatch_22080() -> None:
    with pytest.raises(pl.exceptions.ShapeError):
        pl.select(pl.corr(pl.Series([1, 2]), pl.Series([2, 3, 5])))


def test_corr_cov_lit_produces_zero_nan_26633() -> None:
    df = pl.DataFrame({"a": [1, 3, 2]})
    result_corr = df.select(pl.corr(pl.lit(1), "a"))
    assert math.isnan(result_corr.item())
    result_cov = df.select(pl.cov(pl.lit(1), "a"))
    assert math.isclose(result_cov.item(), 0.0)


def test_corr_cov_lit_broadcast() -> None:
    lf = pl.LazyFrame({"a": [float(i) for i in range(100)]})
    out = lf.select(
        cov=pl.cov("a", pl.lit(1.0)), corr=pl.corr(pl.lit(1.0), "a")
    ).collect()
    assert out["cov"].item() == 0.0
    assert math.isnan(out["corr"].item())


_NUMERIC_DTYPES = [
    pl.Int8,
    pl.Int16,
    pl.Int32,
    pl.UInt8,
    pl.UInt16,
    pl.UInt32,
    pl.Float32,
    pl.Float64,
    pl.Decimal,
]


@pytest.mark.slow
@given(
    s=series(allowed_dtypes=_NUMERIC_DTYPES, min_size=1),
)
@pytest.mark.parametrize("bias", [False, True])
def test_skew_streaming_matches_in_memory(s: pl.Series, bias: bool) -> None:
    df = s.to_frame("a")
    in_memory = df.lazy().select(pl.col("a").skew(bias=bias)).collect()
    streaming = (
        df.lazy().select(pl.col("a").skew(bias=bias)).collect(engine="streaming")
    )
    assert_frame_equal(in_memory, streaming, rel_tol=1e-5)


@pytest.mark.slow
@given(
    s=series(allowed_dtypes=_NUMERIC_DTYPES, min_size=1),
)
@pytest.mark.parametrize("fisher", [False, True])
@pytest.mark.parametrize("bias", [False, True])
def test_kurtosis_streaming_matches_in_memory(
    s: pl.Series, fisher: bool, bias: bool
) -> None:
    df = s.to_frame("a")
    in_memory = (
        df.lazy().select(pl.col("a").kurtosis(fisher=fisher, bias=bias)).collect()
    )
    streaming = (
        df.lazy()
        .select(pl.col("a").kurtosis(fisher=fisher, bias=bias))
        .collect(engine="streaming")
    )
    assert_frame_equal(in_memory, streaming, rel_tol=1e-5)


def test_spearman_corr_constant_column_29315() -> None:
    df = pl.DataFrame({"col1": [0.0] * 245, "col2": list(range(245))})
    assert math.isnan(df.select(pl.corr("col1", "col2", method="spearman")).item())


@pytest.mark.parametrize("n", [117, 245])
def test_pearson_corr_zero_column_29315(n: int) -> None:
    df = pl.DataFrame({"col1": [0.0] * n, "col2": list(range(n))})
    assert math.isnan(df.select(pl.corr("col1", "col2")).item())


def test_skew_kurtosis_chunk_invariance_24960() -> None:
    s = pl.Series("a", [0.0, 1.1288e103], dtype=pl.Float64)
    chunked = pl.concat([s[:1], s[1:]], rechunk=False)
    assert chunked.n_chunks() == 2
    assert s.skew() == 0.0
    assert chunked.skew() == 0.0

    base = pl.Series("a", [0.0, 1.0, 1.0, 4.0, 2.0], dtype=pl.Float64)

    for scale in (1e-300, 1e78, 1e103, 1e305):
        scaled = base * scale
        scaled_chunked = pl.concat([scaled[:2], scaled[2:]], rechunk=False)
        for bias in (True, False):
            exp_s = base.skew(bias=bias)
            assert scaled.skew(bias=bias) == pytest.approx(exp_s)
            assert scaled_chunked.skew(bias=bias) == pytest.approx(exp_s)
            for fisher in (True, False):
                exp_k = base.kurtosis(fisher=fisher, bias=bias)
                assert scaled.kurtosis(fisher=fisher, bias=bias) == pytest.approx(exp_k)
                assert scaled_chunked.kurtosis(
                    fisher=fisher, bias=bias
                ) == pytest.approx(exp_k)

    # Large offset relative to spread should avoid single-chunk cancellation.
    offset = pl.Series("a", [1e16, 1e16 + 10.0], dtype=pl.Float64)
    offset_chunked = pl.concat([offset[:1], offset[1:]], rechunk=False)
    assert offset.skew() == pytest.approx(0.0)
    assert offset_chunked.skew() == pytest.approx(0.0)
    assert offset.kurtosis() == pytest.approx(-2.0)
    assert offset_chunked.kurtosis() == pytest.approx(-2.0)

    # Float32, Int64, and null-containing chunked series.
    f32 = pl.Series("a", [0.0, None, 1e20, 1e20, 4e20], dtype=pl.Float32)
    f32_chunked = pl.concat([f32[:2], f32[2:]], rechunk=False)
    assert f32.skew() == pytest.approx(f32_chunked.skew(), rel=1e-5)
    assert f32.kurtosis() == pytest.approx(f32_chunked.kurtosis(), rel=1e-5)

    i64 = pl.Series("a", [0, None, 10**15, 10**15, 4 * 10**15], dtype=pl.Int64)
    i64_chunked = pl.concat([i64[:2], i64[2:]], rechunk=False)
    assert i64.skew() == pytest.approx(i64_chunked.skew())
    assert i64.kurtosis() == pytest.approx(i64_chunked.kurtosis())

    assert_series_equal(
        (base * 1e103).rolling_skew(window_size=4),
        base.rolling_skew(window_size=4),
    )
    assert_series_equal(
        (base * 1e78).rolling_kurtosis(window_size=4),
        base.rolling_kurtosis(window_size=4),
    )


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_skew_kurtosis_lazy_and_group_by_scale_invariance_24960(
    engine: EngineType,
) -> None:
    base = pl.Series("a", [0.0, 1.0, 1.0, 4.0, 2.0], dtype=pl.Float64)
    expected_skew = base.skew()
    expected_kurt = base.kurtosis()

    for scale in (1e-300, 1e78, 1e103, 1e305):
        scaled = base * scale
        scaled_chunked = pl.concat([scaled[:2], scaled[2:]], rechunk=False)

        lf = pl.LazyFrame({"g": [1, 1, 1, 1, 1], "a": scaled_chunked})
        out = lf.select(
            skew=pl.col("a").skew(),
            kurt=pl.col("a").kurtosis(),
        ).collect(engine=engine)
        assert out["skew"].item() == pytest.approx(expected_skew)
        assert out["kurt"].item() == pytest.approx(expected_kurt)

        gb_slice = (
            lf.group_by("g")
            .agg(
                skew=pl.col("a").skew(),
                kurt=pl.col("a").kurtosis(),
            )
            .collect(engine=engine)
        )
        assert gb_slice["skew"].item() == pytest.approx(expected_skew)
        assert gb_slice["kurt"].item() == pytest.approx(expected_kurt)

        interleaved_vals = [x for v in scaled.to_list() for x in (v, v)]
        lf_idx = pl.LazyFrame(
            {
                "g": [1, 2] * len(base),
                "a": pl.Series("a", interleaved_vals, dtype=pl.Float64),
            }
        )
        gb_idx = (
            lf_idx.group_by("g")
            .agg(
                skew=pl.col("a").skew(),
                kurt=pl.col("a").kurtosis(),
            )
            .sort("g")
            .collect(engine=engine)
        )
        assert gb_idx["skew"].to_list() == pytest.approx([expected_skew, expected_skew])
        assert gb_idx["kurt"].to_list() == pytest.approx([expected_kurt, expected_kurt])
