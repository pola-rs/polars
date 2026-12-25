from __future__ import annotations

import math
import re
from datetime import UTC, date, datetime, time, timedelta
from itertools import permutations
from typing import TYPE_CHECKING, Any, cast
from zoneinfo import ZoneInfo

import numpy as np
import pytest

import polars as pl
from polars._plr import InvalidOperationError
from polars.exceptions import (
    ArgumentRemovedError,
    AttributeRemovedError,
    ChronoFormatWarning,
    ComputeError,
)
from polars.expr.string import _validate_format_argument
from polars.testing import assert_frame_equal, assert_series_equal
from tests.unit.conftest import (
    DATETIME_DTYPES,
    DURATION_DTYPES,
    FLOAT_DTYPES,
    INTEGER_DTYPES,
    NUMERIC_DTYPES,
    TEMPORAL_DTYPES,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from polars._typing import PolarsDataType


def assert_expression_repr_matches(expression: pl.Expr, match: str) -> None:
    """Assert that the `repr` of a given Expression matches expectation."""
    pattern = rf"<Expr \['{re.escape(match)}'\] at 0x[\dA-Fa-f]+>$"
    assert re.search(pattern, repr(expression)) is not None


def test_arg_true() -> None:
    df = pl.DataFrame({"a": [1, 1, 2, 1]})
    res = df.select((pl.col("a") == 1).arg_true())
    expected = pl.DataFrame([pl.Series("a", [0, 1, 3], dtype=pl.get_index_type())])
    assert_frame_equal(res, expected)
    assert res["a"].flags["SORTED_ASC"]


def test_arg_true_slices_and_nulls() -> None:
    total_len = 400
    patterns: list[list[bool | None]] = [
        [False] * total_len,
        [True] * total_len,
        [i % 19 == 0 for i in range(total_len)],  # sparse
        [((i * 1103515245 + 12345) >> 16) & 1 == 1 for i in range(total_len)],  # ~50%
        [None if i % 7 == 0 else i % 2 == 0 for i in range(total_len)],
        [None if i % 7 == 0 else True for i in range(total_len)],
        [None] * total_len,
    ]
    base = [pl.Series("m", p, dtype=pl.Boolean) for p in patterns]

    def check(s: pl.Series, pat: list[bool | None]) -> None:
        idx = [i for i, v in enumerate(pat) if v is True]
        out = s.arg_true()
        assert_series_equal(out, pl.Series("m", idx, dtype=pl.get_index_type()))
        assert out.flags["SORTED_ASC"]

    # Test around SPARSE_MAX_ONES (12), u64 boundaries, and unaligned offsets.
    for length in (0, 1, 12, 13, 63, 64, 65, 127, 128, 129, 300):
        for offset in (0, 1, 3, 8, 9, 65):
            for s_full, pat in zip(base, patterns, strict=True):
                check(s_full.slice(offset, length), pat[offset : offset + length])

    # Multiple chunks with empty, all-null, and sliced arrays.
    chunked = pl.concat(
        [
            base[3].slice(3, 70),
            pl.Series("m", [], dtype=pl.Boolean),
            pl.Series("m", [None, None], dtype=pl.Boolean),
            base[4].slice(9, 140),
            base[5].slice(65, 90),
        ],
        rechunk=False,
    )
    check(chunked, chunked.to_list())


def test_suffix(fruits_cars: pl.DataFrame) -> None:
    df = fruits_cars
    out = df.select([pl.all().name.suffix("_reverse")])
    assert out.columns == ["A_reverse", "fruits_reverse", "B_reverse", "cars_reverse"]


def test_pipe() -> None:
    df = pl.DataFrame({"foo": [1, 2, 3], "bar": [6, None, 8]})

    def _multiply(expr: pl.Expr, mul: int) -> pl.Expr:
        return expr * mul

    result = df.select(
        pl.col("foo").pipe(_multiply, mul=2),
        pl.col("bar").pipe(_multiply, mul=3),
    )

    expected = pl.DataFrame({"foo": [2, 4, 6], "bar": [18, None, 24]})
    assert_frame_equal(result, expected)


def test_prefix(fruits_cars: pl.DataFrame) -> None:
    df = fruits_cars
    out = df.select([pl.all().name.prefix("reverse_")])
    assert out.columns == ["reverse_A", "reverse_fruits", "reverse_B", "reverse_cars"]


def test_filter_where() -> None:
    df = pl.DataFrame({"a": [1, 2, 3, 1, 2, 3], "b": [4, 5, 6, 7, 8, 9]})
    result_filter = df.group_by("a", maintain_order=True).agg(
        pl.col("b").filter(pl.col("b") > 4).alias("c")
    )
    expected = pl.DataFrame({"a": [1, 2, 3], "c": [[7], [5, 8], [6, 9]]})
    assert_frame_equal(result_filter, expected)

    # apply filter constraints using kwargs
    df = pl.DataFrame(
        {
            "key": ["a", "a", "a", "a", "a", "a", "b", "b", "b", "b", "b", "b"],
            "n": [1, 4, 4, 2, 2, 3, 1, 3, 0, 2, 3, 4],
        },
        schema_overrides={"n": pl.UInt8},
    )
    res = (
        df.group_by("key")
        .agg(
            n_0=pl.col("n").filter(n=0),
            n_1=pl.col("n").filter(n=1),
            n_2=pl.col("n").filter(n=2),
            n_3=pl.col("n").filter(n=3),
            n_4=pl.col("n").filter(n=4),
        )
        .sort(by="key")
    )
    assert res.rows() == [
        ("a", [], [1], [2, 2], [3], [4, 4]),
        ("b", [0], [1], [2], [3, 3], [4]),
    ]


def test_len_expr() -> None:
    df = pl.DataFrame({"a": [1, 2, 3, 3, 3], "b": ["a", "a", "b", "a", "a"]})

    out = df.select(pl.len())
    assert out.shape == (1, 1)
    assert cast("int", out.item()) == 5

    out = df.group_by("b", maintain_order=True).agg(pl.len())
    assert out["b"].to_list() == ["a", "b"]
    assert out["len"].to_list() == [4, 1]


def test_map_alias() -> None:
    out = pl.DataFrame({"foo": [1, 2, 3]}).select(
        (pl.col("foo") * 2).name.map(lambda name: f"{name}{name}")
    )
    expected = pl.DataFrame({"foofoo": [2, 4, 6]})
    assert_frame_equal(out, expected)


def test_unique_stable() -> None:
    s = pl.Series("a", [1, 1, 1, 1, 2, 2, 2, 3, 3])
    expected = pl.Series("a", [1, 2, 3])
    assert_series_equal(s.unique(maintain_order=True), expected)


@pytest.mark.parametrize(
    ("dtype_in", "dtype_out"),
    [
        (pl.Int32, pl.Float64),
        (pl.Int64, pl.Float64),
        (pl.UInt8, pl.Float64),
        (pl.Float16, pl.Float16),
        (pl.Float32, pl.Float32),
        (pl.Float64, pl.Float64),
        (pl.Decimal(10, 2), pl.Float64),
    ],
)
@pytest.mark.parametrize("normalize", [True, False])
def test_entropy_dtypes(
    dtype_in: PolarsDataType, dtype_out: PolarsDataType, normalize: bool
) -> None:
    a = pl.Series("a", [1, 3, 9, 4, 10], dtype=dtype_in)
    lf = pl.LazyFrame([a])

    a_np = a.cast(pl.Float64).to_numpy()
    if normalize:
        a_np = a_np / a_np.sum()
    expected = -np.sum(a_np * np.log(a_np))

    result = lf.select(pl.col("a").entropy(normalize=normalize))
    assert result.collect_schema() == pl.Schema({"a": dtype_out})
    assert result.collect_schema() == result.collect().schema
    rel = 1e-2 if dtype_in == pl.Float16 else 1e-6
    assert result.collect().item() == pytest.approx(expected, rel=rel)


LN2 = math.log(2)
NAN = float("nan")
INF = float("inf")

# (values, expected with normalize=True, expected with normalize=False)
ENTROPY_CORNER_CASES: list[tuple[list[float | None], float, float]] = [
    ([2.0], 0.0, -2 * LN2),
    ([0.5], 0.0, 0.5 * LN2),
    ([None], NAN, 0.0),
    ([None, None], NAN, 0.0),
    ([0.0], NAN, 0.0),
    ([-0.0], NAN, 0.0),
    ([0.0, 0.0], NAN, 0.0),
    ([0.5, 0.5, 0.0], LN2, LN2),
    ([1.0, 0.0], 0.0, 0.0),
    ([None, 0.5, 0.5, None, 0.0], LN2, LN2),
    ([-1.0], NAN, NAN),
    ([-1.0, -1.0], NAN, NAN),
    ([-1.0, 1.0], NAN, NAN),
    ([1.0, -1.0, 1.0], NAN, NAN),
    ([NAN], NAN, NAN),
    ([INF], NAN, -INF),
    ([1.0, INF], NAN, -INF),
    ([-5e-324, 2.0], NAN, NAN),
]


def assert_entropy_equal(result: float, expected: float) -> None:
    if math.isnan(expected):
        assert math.isnan(result)
    else:
        assert result == pytest.approx(expected)


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize(
    ("values", "expected_norm", "expected_raw"), ENTROPY_CORNER_CASES
)
def test_entropy_corner_cases_30688(
    values: list[float | None],
    expected_norm: float,
    expected_raw: float,
    normalize: bool,
) -> None:
    lf = pl.LazyFrame({"a": values}, schema={"a": pl.Float64})
    q = lf.select(pl.col("a").entropy(normalize=normalize))
    assert_entropy_equal(
        q.collect().item(), expected_norm if normalize else expected_raw
    )


@pytest.mark.parametrize(
    ("normalize", "expected"), [(True, 1.4591479170272448), (False, -6.754887502163468)]
)
def test_entropy_base_30688(normalize: bool, expected: float) -> None:
    lf = pl.LazyFrame({"a": [1.0, 2.0, 3.0, 0.0]})
    q = lf.select(pl.col("a").entropy(base=2, normalize=normalize))
    assert_entropy_equal(q.collect().item(), expected)


@pytest.mark.parametrize(("normalize", "expected"), [(True, NAN), (False, 0.0)])
@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64, pl.Int64])
def test_entropy_empty_30688(
    normalize: bool, expected: float, dtype: PolarsDataType
) -> None:
    lf = pl.LazyFrame({"a": []}, schema={"a": dtype})
    q = lf.select(pl.col("a").entropy(normalize=normalize))
    assert_entropy_equal(q.collect().item(), expected)


@pytest.mark.parametrize("normalize", [True, False])
def test_entropy_corner_cases_group_by_30688(normalize: bool) -> None:
    lf = pl.LazyFrame(
        {
            "g": [
                i
                for i, (values, _, _) in enumerate(ENTROPY_CORNER_CASES)
                for _ in values
            ],
            "a": [v for values, _, _ in ENTROPY_CORNER_CASES for v in values],
        },
        schema={"g": pl.Int64, "a": pl.Float64},
    )
    out = lf.group_by("g").agg(pl.col("a").entropy(normalize=normalize)).collect()
    result = dict(zip(out["g"], out["a"], strict=True))
    assert len(result) == len(ENTROPY_CORNER_CASES)
    for i, (_, expected_norm, expected_raw) in enumerate(ENTROPY_CORNER_CASES):
        assert_entropy_equal(result[i], expected_norm if normalize else expected_raw)


X_LOG_Y_CASES = [
    # (x, y, x * log2(y))
    (0.0, 0.0, 0.0),
    (-0.0, 2.0, 0.0),
    (0.0, -1.0, 0.0),
    (0.0, INF, 0.0),
    (0.0, NAN, NAN),
    (1.0, 1.0, 0.0),
    (1.0, 2.0, 1.0),
    (3.0, 8.0, 9.0),
    (-1.0, 2.0, -1.0),
    (2.0, -1.0, NAN),
    (NAN, 2.0, NAN),
    (INF, 2.0, INF),
    (1.0, INF, INF),
    (None, 2.0, None),
    (1.0, None, None),
]


@pytest.mark.parametrize("dtype", [pl.Float16, pl.Float32, pl.Float64])
def test_x_log_y(dtype: pl.DataType) -> None:
    df = pl.DataFrame(
        {
            "x": [x for x, _, _ in X_LOG_Y_CASES],
            "y": [y for _, y, _ in X_LOG_Y_CASES],
        },
        schema={"x": dtype, "y": dtype},
    )
    expected = pl.Series("x", [e for _, _, e in X_LOG_Y_CASES], dtype=dtype)
    assert_series_equal(df["x"].x_log_y(df["y"], base=2), expected)
    out = df.lazy().select(pl.col("x").x_log_y("y", base=2)).collect()
    assert_series_equal(out.to_series(), expected)


@pytest.mark.parametrize(
    ("x_dtype", "y_dtype", "out_dtype"),
    [
        (pl.Int64, pl.Int64, pl.Float64),
        (pl.Boolean, pl.UInt8, pl.Float64),
        (pl.Decimal(10, 2), pl.Int64, pl.Float64),
        (pl.Float32, pl.Int16, pl.Float32),
        (pl.Int16, pl.Float32, pl.Float32),
        (pl.UInt8, pl.Float16, pl.Float16),
        (pl.Float32, pl.Int64, pl.Float64),
        (pl.Int32, pl.Float16, pl.Float64),
        (pl.Float32, pl.Float64, pl.Float64),
        (pl.Float16, pl.Float32, pl.Float32),
    ],
)
def test_x_log_y_dtype(
    x_dtype: pl.DataType, y_dtype: pl.DataType, out_dtype: pl.DataType
) -> None:
    lf = pl.LazyFrame({"x": [0, 1, 1], "y": [0, 1, 4]}).cast(
        {"x": x_dtype, "y": y_dtype}
    )
    q = lf.select(pl.col("x").x_log_y("y", base=2))
    expected = pl.DataFrame({"x": [0.0, 0.0, 2.0]}, schema={"x": out_dtype})
    assert q.collect_schema() == expected.schema
    assert_frame_equal(q.collect(), expected)


def test_x_log_y_broadcast() -> None:
    df = pl.DataFrame({"a": [0, 1, 2]})
    out = df.select(
        x_scalar=pl.lit(2).x_log_y("a", base=2),
        y_scalar=pl.col("a").x_log_y(pl.lit(4), base=2),
    )
    expected = pl.DataFrame({"x_scalar": [-INF, 0.0, 2.0], "y_scalar": [0.0, 2.0, 4.0]})
    assert_frame_equal(out, expected)


def test_x_log_y_invalid_dtype() -> None:
    df = pl.DataFrame({"x": [1.0], "s": ["a"]})
    with pytest.raises(InvalidOperationError, match="x_log_y"):
        df.select(pl.col("x").x_log_y("s"))


@pytest.mark.parametrize(
    "s",
    [
        pl.Series("a", [date(2020, 1, 1), date(2021, 1, 1)]),
        pl.Series("a", [datetime(2020, 1, 1), datetime(2021, 1, 1)]),
        pl.Series("a", [timedelta(days=1), timedelta(days=2)]),
        pl.Series("a", [time(1, 0), time(2, 0)]),
        pl.Series("a", ["x", "y"], dtype=pl.Categorical),
        pl.Series("a", ["x", "y"]),
    ],
)
def test_entropy_invalid_dtype(s: pl.Series) -> None:
    lf = pl.LazyFrame([s])
    q = lf.select(pl.col("a").entropy())

    # planner: schema resolution must reject the input dtype
    with pytest.raises(InvalidOperationError):
        q.collect_schema()

    # engine: execution must error rather than compute on the physical repr
    with pytest.raises(InvalidOperationError):
        q.collect()


@pytest.mark.parametrize(
    "dtype",
    FLOAT_DTYPES,
)
def test_log_broadcast(dtype: pl.DataType) -> None:
    a = pl.Series("a", [1, 3, 9, 27, 81], dtype=dtype)
    b = pl.Series("a", [3, 3, 9, 3, 9], dtype=dtype)

    assert_series_equal(a.log(b), pl.Series("a", [0, 1, 1, 3, 2], dtype=dtype))
    assert_series_equal(
        a.log(pl.Series("a", [3], dtype=dtype)),
        pl.Series("a", [0, 1, 2, 3, 4], dtype=dtype),
    )
    assert_series_equal(
        pl.Series("a", [81], dtype=dtype).log(b),
        pl.Series("a", [4, 4, 2, 4, 2], dtype=dtype),
    )


@pytest.mark.parametrize(
    ("dtype", "expected_dtype"),
    [
        (pl.Float64, pl.Float64),
        (pl.Float32, pl.Float32),
        (pl.Float16, pl.Float16),
        (pl.Int32, pl.Float64),
        (pl.Int64, pl.Float64),
    ],
)
def test_log_broadcast_upcasting(
    dtype: pl.DataType, expected_dtype: pl.DataType
) -> None:
    a = pl.Series("a", [1, 3, 9, 27, 81], dtype=dtype)
    b = pl.Series("a", [3, 3, 9, 3, 9], dtype=dtype)
    expected = pl.Series("a", [0, 1, 1, 3, 2], dtype=expected_dtype)

    assert_series_equal(a.log(b), expected)


@pytest.mark.parametrize(
    ("dtype_a", "dtype_base", "dtype_out"),
    [
        (pl.Float16, pl.Float16, pl.Float16),
        (pl.Float16, pl.Float32, pl.Float16),
        (pl.Float16, pl.Float64, pl.Float16),
        (pl.Float32, pl.Float16, pl.Float32),
        (pl.Float32, pl.Float32, pl.Float32),
        (pl.Float32, pl.Float64, pl.Float32),
        (pl.Float64, pl.Float16, pl.Float64),
        (pl.Float64, pl.Float32, pl.Float64),
        (pl.Float64, pl.Float64, pl.Float64),
        (pl.Float16, pl.Int32, pl.Float16),
        (pl.Float32, pl.Int32, pl.Float32),
        (pl.Float64, pl.Int32, pl.Float64),
        (pl.Int32, pl.Float16, pl.Float16),
        (pl.Int32, pl.Float32, pl.Float32),
        (pl.Int32, pl.Float64, pl.Float64),
        (pl.Decimal(21, 3), pl.Decimal(21, 3), pl.Float64),
        (pl.Int32, pl.Int32, pl.Float64),
    ],
)
def test_log(
    dtype_a: PolarsDataType,
    dtype_base: PolarsDataType,
    dtype_out: PolarsDataType,
) -> None:
    a = pl.Series("a", [1, 3, 9, 27, 81], dtype=dtype_a)
    base = pl.Series("base", [3, 3, 9, 3, 9], dtype=dtype_base)
    lf = pl.LazyFrame([a, base])

    result = lf.select(pl.col("a").log(pl.col("base")))
    expected = pl.DataFrame({"a": pl.Series([0, 1, 1, 3, 2], dtype=dtype_out)})

    assert_frame_equal(result.collect(), expected)
    assert result.collect_schema() == expected.schema, (
        f"{result.collect_schema()} != {expected.schema}"
    )


@pytest.mark.parametrize(
    ("dtype_in", "dtype_out"),
    [
        (pl.Int32, pl.Float64),
        (pl.Int64, pl.Float64),
        (pl.UInt8, pl.Float64),
        (pl.Float16, pl.Float16),
        (pl.Float32, pl.Float32),
        (pl.Float64, pl.Float64),
        (pl.Decimal(10, 2), pl.Float64),
    ],
)
def test_exp_log1p(dtype_in: PolarsDataType, dtype_out: PolarsDataType) -> None:
    a = pl.Series("a", [1, 3, 9, 4, 10], dtype=dtype_in)
    lf = pl.LazyFrame([a])
    a_np = a.cast(pl.Float64).to_numpy()

    # exp
    result = lf.select(pl.col("a").exp())
    expected = pl.Series("a", np.exp(a_np)).cast(dtype_out).to_frame()
    assert_frame_equal(result.collect(), expected)
    assert result.collect_schema() == expected.schema

    # log1p
    result = lf.select(pl.col("a").log1p())
    expected = pl.Series("a", np.log1p(a_np)).cast(dtype_out).to_frame()
    assert_frame_equal(result.collect(), expected)
    assert result.collect_schema() == expected.schema


@pytest.mark.parametrize(
    ("dtype_in", "dtype_out"),
    [
        (pl.Boolean, pl.Float64),
        (pl.Int32, pl.Float64),
        (pl.Int64, pl.Float64),
        (pl.Decimal(10, 2), pl.Float64),
        (pl.Float16, pl.Float16),
        (pl.Float32, pl.Float32),
        (pl.Float64, pl.Float64),
    ],
)
@pytest.mark.parametrize(
    ("name", "reference"), [("erf", math.erf), ("erfc", math.erfc)]
)
def test_erf_erfc(
    dtype_in: PolarsDataType,
    dtype_out: PolarsDataType,
    name: str,
    reference: Callable[[float], float],
) -> None:
    values = [True, False] if dtype_in == pl.Boolean else [-3, -1, 0, 1, 2, None]
    a = pl.Series("a", values, dtype=dtype_in)
    lf = pl.LazyFrame([a])

    result = lf.select(getattr(pl.col("a"), name)())
    expected = pl.Series(
        "a", [None if v is None else reference(float(v)) for v in values]
    ).cast(dtype_out)
    assert_frame_equal(result.collect(), expected.to_frame())
    assert result.collect_schema() == expected.to_frame().schema
    assert_series_equal(getattr(a, name)(), expected)


@pytest.mark.parametrize(
    "s",
    [
        pl.Series("a", [{"a": 1, "b": "x"}]),
        pl.Series("a", ["1", "2", "3"]),
        pl.Series("a", [date(2020, 1, 1), date(2021, 1, 1)]),
        pl.Series("a", [[1, 2], [3]]),
    ],
)
def test_exp_log1p_invalid_dtype_29102(s: pl.Series) -> None:
    lf = pl.LazyFrame([s])

    for expr in (pl.col("a").exp(), pl.col("a").log1p()):
        q = lf.select(expr)

        # planner: schema resolution must reject the input dtype
        with pytest.raises(InvalidOperationError):
            q.collect_schema()

        # engine: execution must error, not segfault
        with pytest.raises(InvalidOperationError):
            q.collect()


@pytest.mark.parametrize(
    "s",
    [
        pl.Series("a", [{"a": 1, "b": "x"}]),
        pl.Series("a", ["1", "2", "3"]),
        pl.Series("a", [date(2020, 1, 1), date(2021, 1, 1)]),
        pl.Series("a", [[1, 2], [3]]),
    ],
)
def test_log_invalid_dtype_29189(s: pl.Series) -> None:
    lf = pl.LazyFrame([s])

    for expr in (pl.col("a").log(), pl.col("a").log2(), pl.col("a").log10()):
        q = lf.select(expr)

        with pytest.raises(InvalidOperationError):
            q.collect_schema()

        with pytest.raises(InvalidOperationError):
            q.collect()


@pytest.mark.parametrize(
    ("dtype_in", "dtype_out"),
    [
        (pl.Int32, pl.Float64),
        (pl.UInt64, pl.Float64),
        (pl.Decimal(10, 2), pl.Float64),
        (pl.Float16, pl.Float16),
        (pl.Float32, pl.Float32),
        (pl.Float64, pl.Float64),
    ],
)
def test_log2_log10_exact_31358(
    dtype_in: PolarsDataType, dtype_out: PolarsDataType
) -> None:
    lf = pl.LazyFrame(
        {"a": [1, 2, 4, 8, None], "b": [1, 10, 100, 1000, None]},
        schema={"a": dtype_in, "b": dtype_in},
    )
    q = lf.select(pl.col("a").log2(), pl.col("b").log10())
    expected = pl.DataFrame(
        {"a": [0, 1, 2, 3, None], "b": [0, 1, 2, 3, None]},
        schema={"a": dtype_out, "b": dtype_out},
    )
    assert q.collect_schema() == expected.schema
    assert_frame_equal(q.collect(), expected, check_exact=True)


def test_log2_exact_large_31358() -> None:
    s = pl.Series([2.0**29, 2.0**31])
    assert_series_equal(s.log2(), pl.Series([29.0, 31.0]), check_exact=True)


def test_log_default_base() -> None:
    s = pl.Series([1.0, math.e, 10.0, 0.0, -1.0, None])
    expected = pl.Series([0.0, 1.0, math.log(10.0), -math.inf, math.nan, None])
    assert_series_equal(s.log(), expected)
    assert_series_equal(s.log(None), expected)

    # Dividing by the logarithm of a Float32 `e` gives a different result.
    s = pl.Series([2.0], dtype=pl.Float32)
    expected = pl.Series([math.log(2.0)], dtype=pl.Float32)
    assert_series_equal(s.log(), expected, check_exact=True)


def test_log_invalid_base_dtype_29189() -> None:
    lf = pl.LazyFrame({"a": [1.0, 2.0], "b": [{"x": 1}, {"x": 2}]})
    q = lf.select(pl.col("a").log(pl.col("b")))

    with pytest.raises(InvalidOperationError):
        q.collect_schema()

    with pytest.raises(InvalidOperationError):
        q.collect()


def test_dot_in_group_by() -> None:
    df = pl.DataFrame(
        {
            "group": ["a", "a", "a", "b", "b", "b"],
            "x": [1, 1, 1, 1, 1, 1],
            "y": [1, 2, 3, 4, 5, 6],
        }
    )

    result = df.group_by("group", maintain_order=True).agg(
        pl.col("x").dot("y").alias("dot")
    )
    expected = pl.DataFrame({"group": ["a", "b"], "dot": [6, 15]})
    assert_frame_equal(result, expected)


def test_dtype_col_selection() -> None:
    df = pl.DataFrame(
        data=[],
        schema={
            "a1": pl.Datetime,
            "a2": pl.Datetime("ms"),
            "a3": pl.Datetime("ms"),
            "a4": pl.Datetime("ns"),
            "b": pl.Date,
            "c": pl.Time,
            "d1": pl.Duration,
            "d2": pl.Duration("ms"),
            "d3": pl.Duration("us"),
            "d4": pl.Duration("ns"),
            "e": pl.Int8,
            "f": pl.Int16,
            "g": pl.Int32,
            "h": pl.Int64,
            "i": pl.Float32,
            "j": pl.Float64,
            "k": pl.UInt8,
            "l": pl.UInt16,
            "m": pl.UInt32,
            "n": pl.UInt64,
            "o": pl.Float16,
        },
    )
    assert df.select(pl.col(INTEGER_DTYPES)).columns == [
        "e",
        "f",
        "g",
        "h",
        "k",
        "l",
        "m",
        "n",
    ]
    assert df.select(pl.col(FLOAT_DTYPES)).columns == ["i", "j", "o"]
    assert df.select(pl.col(NUMERIC_DTYPES)).columns == [
        "e",
        "f",
        "g",
        "h",
        "i",
        "j",
        "k",
        "l",
        "m",
        "n",
        "o",
    ]
    assert df.select(pl.col(TEMPORAL_DTYPES)).columns == [
        "a1",
        "a2",
        "a3",
        "a4",
        "b",
        "c",
        "d1",
        "d2",
        "d3",
        "d4",
    ]
    assert df.select(pl.col(DATETIME_DTYPES)).columns == [
        "a1",
        "a2",
        "a3",
        "a4",
    ]
    assert df.select(pl.col(DURATION_DTYPES)).columns == [
        "d1",
        "d2",
        "d3",
        "d4",
    ]


def test_list_eval_expression() -> None:
    df = pl.DataFrame({"a": [1, 8, 3], "b": [4, 5, 2]})

    for parallel in [True, False]:
        assert df.with_columns(
            pl.concat_list(["a", "b"])
            .list.eval(pl.element().rank(), parallel=parallel)
            .alias("rank")
        ).to_dict(as_series=False) == {
            "a": [1, 8, 3],
            "b": [4, 5, 2],
            "rank": [[1.0, 2.0], [2.0, 1.0], [2.0, 1.0]],
        }

        assert df["a"].reshape((1, -1)).arr.to_list().list.eval(
            pl.element(), parallel=parallel
        ).to_list() == [[1, 8, 3]]


def test_null_count_expr() -> None:
    df = pl.DataFrame({"key": ["a", "b", "b", "a"], "val": [1, 2, None, 1]})

    assert df.select([pl.all().null_count()]).to_dict(as_series=False) == {
        "key": [0],
        "val": [1],
    }


def test_pos_neg() -> None:
    df = pl.DataFrame(
        {
            "x": [3, 2, 1],
            "y": [6, 7, 8],
        }
    ).with_columns(-pl.col("x"), +pl.col("y"), -pl.lit(1))

    # #11149: ensure that we preserve the output name (where available)
    assert df.to_dict(as_series=False) == {
        "x": [-3, -2, -1],
        "y": [6, 7, 8],
        "literal": [-1, -1, -1],
    }


def test_power_by_expression() -> None:
    out = pl.DataFrame(
        {"a": [1, None, None, 4, 5, 6], "b": [1, 2, None, 4, None, 6]}
    ).select(
        pl.col("a").pow(pl.col("b")).alias("pow_expr"),
        (pl.col("a") ** pl.col("b")).alias("pow_op"),
        (2 ** pl.col("b")).alias("pow_op_left"),
    )

    for pow_col in ("pow_expr", "pow_op"):
        assert out[pow_col].to_list() == [1.0, None, None, 256.0, None, 46656.0]
    assert out["pow_op_left"].to_list() == [2.0, 4.0, None, 16.0, None, 64.0]


@pytest.mark.may_fail_cloud  # reason: chunking
def test_expression_appends() -> None:
    df = pl.DataFrame({"a": [1, 1, 2]})

    assert df.select(pl.repeat(None, 3).append(pl.col("a"))).n_chunks() == 2

    out = df.select(pl.concat([pl.repeat(None, 3), pl.col("a")], rechunk=True))
    assert out.n_chunks() == 1
    assert out.to_series().to_list() == [None, None, None, 1, 1, 2]


def test_arr_contains() -> None:
    df_groups = pl.DataFrame(
        {
            "animals": [
                ["cat", "mouse", "dog"],
                ["dog", "hedgehog", "mouse", "cat"],
                ["peacock", "mouse", "aardvark"],
            ],
        }
    )
    # string array contains
    assert df_groups.lazy().filter(
        pl.col("animals").list.contains("mouse"),
    ).collect().to_dict(as_series=False) == {
        "animals": [
            ["cat", "mouse", "dog"],
            ["dog", "hedgehog", "mouse", "cat"],
            ["peacock", "mouse", "aardvark"],
        ]
    }
    # string array contains and *not* contains
    assert df_groups.filter(
        pl.col("animals").list.contains("mouse"),
        ~pl.col("animals").list.contains("hedgehog"),
    ).to_dict(as_series=False) == {
        "animals": [
            ["cat", "mouse", "dog"],
            ["peacock", "mouse", "aardvark"],
        ],
    }


def test_logical_boolean() -> None:
    # note, cannot use expressions in logical
    # boolean context (eg: and/or/not operators)
    with pytest.raises(TypeError, match="ambiguous"):
        pl.col("colx") and pl.col("coly")  # type: ignore[redundant-expr]

    with pytest.raises(TypeError, match="ambiguous"):
        pl.col("colx") or pl.col("coly")  # type: ignore[redundant-expr]

    df = pl.DataFrame({"a": [1, 2, 3, 4, 5], "b": [1, 2, 3, 4, 5]})

    with pytest.raises(TypeError, match="ambiguous"):
        df.select([(pl.col("a") > pl.col("b")) and (pl.col("b") > pl.col("b"))])

    with pytest.raises(TypeError, match="ambiguous"):
        df.select([(pl.col("a") > pl.col("b")) or (pl.col("b") > pl.col("b"))])


def test_lit_dtypes() -> None:
    def lit_series(value: Any, dtype: PolarsDataType | None) -> pl.Series:
        return pl.select(pl.lit(value, dtype=dtype)).to_series()

    d = datetime(2049, 10, 5, 1, 2, 3, 987654)
    d_ms = datetime(2049, 10, 5, 1, 2, 3, 987000)
    d_tz = datetime(2049, 10, 5, 1, 2, 3, 987654, tzinfo=ZoneInfo("Asia/Kathmandu"))

    td = timedelta(days=942, hours=6, microseconds=123456)
    td_ms = timedelta(days=942, seconds=21600, microseconds=123000)

    df = pl.DataFrame(
        {
            "dtm_ms": lit_series(d, pl.Datetime("ms")),
            "dtm_us": lit_series(d, pl.Datetime("us")),
            "dtm_ns": lit_series(d, pl.Datetime("ns")),
            "dtm_aware_0": lit_series(d, pl.Datetime("us", "Asia/Kathmandu")),
            "dtm_aware_1": lit_series(d_tz, pl.Datetime("us")),
            "dtm_aware_2": lit_series(d_tz, None),
            "dtm_aware_3": lit_series(d, pl.Datetime(time_zone="Asia/Kathmandu")),
            "dur_ms": lit_series(td, pl.Duration("ms")),
            "dur_us": lit_series(td, pl.Duration("us")),
            "dur_ns": lit_series(td, pl.Duration("ns")),
            "f16": lit_series(0, pl.Float16),
            "f32": lit_series(0, pl.Float32),
            "f64": lit_series(0, pl.Float64),
            "u16": lit_series(0, pl.UInt16),
            "i16": lit_series(0, pl.Int16),
            "i64": lit_series(pl.Series([8]), None),
            "list_i64": lit_series(pl.Series([[1, 2, 3]]), None),
        }
    )
    assert df.dtypes == [
        pl.Datetime("ms"),
        pl.Datetime("us"),
        pl.Datetime("ns"),
        pl.Datetime("us", "Asia/Kathmandu"),
        pl.Datetime("us", "Asia/Kathmandu"),
        pl.Datetime("us", "Asia/Kathmandu"),
        pl.Datetime("us", "Asia/Kathmandu"),
        pl.Duration("ms"),
        pl.Duration("us"),
        pl.Duration("ns"),
        pl.Float16,
        pl.Float32,
        pl.Float64,
        pl.UInt16,
        pl.Int16,
        pl.Int64,
        pl.List(pl.Int64),
    ]
    assert df.row(0) == (
        d_ms,
        d,
        d,
        d_tz,
        d_tz,
        d_tz,
        d_tz,
        td_ms,
        td,
        td,
        0,
        0,
        0,
        0,
        0,
        8,
        [1, 2, 3],
    )


def test_lit_empty_tu() -> None:
    td = timedelta(1)
    assert pl.select(pl.lit(td, dtype=pl.Duration)).item() == td
    assert pl.select(pl.lit(td, dtype=pl.Duration)).dtypes[0].time_unit == "us"  # type: ignore[attr-defined]

    t = datetime(2023, 1, 1)
    assert pl.select(pl.lit(t, dtype=pl.Datetime)).item() == t
    assert pl.select(pl.lit(t, dtype=pl.Datetime)).dtypes[0].time_unit == "us"  # type: ignore[attr-defined]


def test_incompatible_lit_dtype() -> None:
    with pytest.raises(
        TypeError,
        match=r"time zone of dtype \('Asia/Kathmandu'\) differs from time zone of value \(datetime.timezone.utc\)",
    ):
        pl.lit(
            datetime(2020, 1, 1, tzinfo=UTC),
            dtype=pl.Datetime("us", "Asia/Kathmandu"),
        )


def test_lit_dtype_utc() -> None:
    result = pl.select(
        pl.lit(
            datetime(2020, 1, 1, tzinfo=ZoneInfo("Asia/Kathmandu")),
            dtype=pl.Datetime("us", "Asia/Kathmandu"),
        )
    )
    expected = pl.DataFrame(
        {"literal": [datetime(2019, 12, 31, 18, 15, tzinfo=UTC)]}
    ).select(pl.col("literal").dt.convert_time_zone("Asia/Kathmandu"))
    assert_frame_equal(result, expected)


@pytest.mark.parametrize(
    ("input", "expected"),
    [
        (("a",), ["b", "c"]),
        (("a", "b"), ["c"]),
        ((["a", "b"],), ["c"]),
        ((pl.Int64,), ["c"]),
        ((pl.String, pl.Float32), ["a", "b"]),
        (([pl.String, pl.Float32],), ["a", "b"]),
    ],
)
def test_exclude(input: tuple[Any, ...], expected: list[str]) -> None:
    df = pl.DataFrame(schema={"a": pl.Int64, "b": pl.Int64, "c": pl.String})
    assert df.select(pl.all().exclude(*input)).columns == expected


@pytest.mark.parametrize("input", [(5,), (["a"], date.today()), (pl.Int64, "a")])
def test_exclude_invalid_input(input: tuple[Any, ...]) -> None:
    df = pl.DataFrame(schema=["a", "b", "c"])
    with pytest.raises(TypeError):
        df.select(pl.all().exclude(*input))


def test_operators_vs_expressions() -> None:
    df = pl.DataFrame(
        data={
            "x": [5, 6, 7, 4, 8],
            "y": [1.5, 2.5, 1.0, 4.0, -5.75],
            "z": [-9, 2, -1, 4, 8],
        }
    )
    for c1, c2 in permutations("xyz", r=2):
        df_op = df.select(
            a=pl.col(c1) == pl.col(c2),
            b=pl.col(c1) // pl.col(c2),
            c=pl.col(c1) > pl.col(c2),
            d=pl.col(c1) >= pl.col(c2),
            e=pl.col(c1) < pl.col(c2),
            f=pl.col(c1) <= pl.col(c2),
            g=pl.col(c1) % pl.col(c2),
            h=pl.col(c1) != pl.col(c2),
            i=pl.col(c1) - pl.col(c2),
            j=pl.col(c1) / pl.col(c2),
            k=pl.col(c1) * pl.col(c2),
            l=pl.col(c1) + pl.col(c2),
        )
        df_expr = df.select(
            a=pl.col(c1).eq(pl.col(c2)),
            b=pl.col(c1).floordiv(pl.col(c2)),
            c=pl.col(c1).gt(pl.col(c2)),
            d=pl.col(c1).ge(pl.col(c2)),
            e=pl.col(c1).lt(pl.col(c2)),
            f=pl.col(c1).le(pl.col(c2)),
            g=pl.col(c1).mod(pl.col(c2)),
            h=pl.col(c1).ne(pl.col(c2)),
            i=pl.col(c1).sub(pl.col(c2)),
            j=pl.col(c1).truediv(pl.col(c2)),
            k=pl.col(c1).mul(pl.col(c2)),
            l=pl.col(c1).add(pl.col(c2)),
        )
        assert_frame_equal(df_op, df_expr)

    # xor - only int cols
    assert_frame_equal(
        df.select(pl.col("x") ^ pl.col("z")),
        df.select(pl.col("x").xor(pl.col("z"))),
    )

    # and (&) or (|) chains
    assert_frame_equal(
        df.select(
            all=(pl.col("x") >= pl.col("z")).and_(
                pl.col("y") >= pl.col("z"),
                pl.col("y") == pl.col("y"),
                pl.col("z") <= pl.col("x"),
                pl.col("y") != pl.col("x"),
            )
        ),
        df.select(
            all=(
                (pl.col("x") >= pl.col("z"))
                & (pl.col("y") >= pl.col("z"))
                & (pl.col("y") == pl.col("y"))
                & (pl.col("z") <= pl.col("x"))
                & (pl.col("y") != pl.col("x"))
            )
        ),
    )

    assert_frame_equal(
        df.select(
            any=(pl.col("x") == pl.col("y")).or_(
                pl.col("x") == pl.col("y"),
                pl.col("y") == pl.col("z"),
                pl.col("y").cast(int) == pl.col("z"),
            )
        ),
        df.select(
            any=(pl.col("x") == pl.col("y"))
            | (pl.col("x") == pl.col("y"))
            | (pl.col("y") == pl.col("z"))
            | (pl.col("y").cast(int) == pl.col("z"))
        ),
    )


def test_head() -> None:
    df = pl.DataFrame({"a": [1, 2, 3, 4, 5]})
    assert df.select(pl.col("a").head(0)).to_dict(as_series=False) == {"a": []}
    assert df.select(pl.col("a").head(3)).to_dict(as_series=False) == {"a": [1, 2, 3]}
    assert df.select(pl.col("a").head(10)).to_dict(as_series=False) == {
        "a": [1, 2, 3, 4, 5]
    }
    assert df.select(pl.col("a").head(pl.len() // 2)).to_dict(as_series=False) == {
        "a": [1, 2]
    }


def test_tail() -> None:
    df = pl.DataFrame({"a": [1, 2, 3, 4, 5]})
    assert df.select(pl.col("a").tail(0)).to_dict(as_series=False) == {"a": []}
    assert df.select(pl.col("a").tail(3)).to_dict(as_series=False) == {"a": [3, 4, 5]}
    assert df.select(pl.col("a").tail(10)).to_dict(as_series=False) == {
        "a": [1, 2, 3, 4, 5]
    }
    assert df.select(pl.col("a").tail(pl.len() // 2)).to_dict(as_series=False) == {
        "a": [4, 5]
    }


def test_repr_short_expression() -> None:
    expr = pl.functions.all().len().name.prefix("length-long:")
    assert_expression_repr_matches(
        expression=expr,
        match="cs.all().len().name.prefix(len…",
    )


def test_repr_long_expression() -> None:
    expr = pl.functions.col(pl.String).str.count_matches("")
    assert_expression_repr_matches(
        expression=expr,
        match="cs.string().str.count_matches(…",
    )


def test_repr_gather() -> None:
    assert_expression_repr_matches(
        expression=pl.col("a").gather(0),
        match='col("a").gather(dyn int: 0)',
    )
    assert_expression_repr_matches(
        expression=pl.col("a").get(0),
        match='col("a").get(dyn int: 0)',
    )


def test_repr_miscellaneous() -> None:
    expr = pl.struct("x", pl.col("y"), pl.col("z").sin() ** 2)
    assert_expression_repr_matches(
        expression=expr,
        match='as_struct("x", "y", col("z").s…',
    )
    full_repr = expr._pyexpr.to_str()
    assert full_repr == 'as_struct("x", "y", col("z").sin().pow([dyn int: 2]))'


def test_replace_no_cse() -> None:
    plan = (
        pl.LazyFrame({"a": [1], "b": [2]})
        .select([(pl.col("a") * pl.col("a")).sum().replace(1, None)])
        .explain()
    )
    assert "POLARS_CSER" not in plan


def test_slice_rejects_non_integral() -> None:
    df = pl.LazyFrame({"a": [0, 1, 2, 3], "b": [1.5, 2, 3, 4]})

    with pytest.raises(pl.exceptions.InvalidOperationError):
        df.select(pl.col("a").slice(pl.col("b").first(), None)).collect()

    with pytest.raises(pl.exceptions.InvalidOperationError):
        df.select(pl.col("a").slice(0, pl.col("b").max())).collect()

    with pytest.raises(pl.exceptions.InvalidOperationError):
        df.select(pl.col("a").slice(pl.lit("1"), None)).collect()


def test_slice() -> None:
    data = {"a": [0, 1, 2, 3], "b": [1, 2, 3, 4]}
    df = pl.DataFrame(data)

    result = df.select(pl.col("a").slice(1))
    expected = pl.DataFrame({"a": data["a"][1:]})
    assert_frame_equal(result, expected)

    result = df.select(pl.all().slice(1, 1))
    expected = pl.DataFrame({"a": data["a"][1:2], "b": data["b"][1:2]})
    assert_frame_equal(result, expected)


@pytest.mark.parametrize(
    ("format", "bad_pattern"),
    [
        ("%Y-%m-%d %H:%M:%S.%f", ".%f"),
        ("%Y-%m-%d %H:%M:%S%f", "%f"),
    ],
)
def test_validate_format_argument_raises_chrono_format_warning(
    format: str, bad_pattern: str
) -> None:
    with pytest.raises(
        ChronoFormatWarning,
        match=rf"Detected the pattern `{re.escape(bad_pattern)}`",
    ):
        _validate_format_argument(format)


@pytest.mark.parametrize(
    ("compatible_set"),
    [
        [pl.UInt8, pl.Int8],
        [pl.UInt16, pl.Int16, pl.Float16],
        [pl.UInt32, pl.Int32, pl.Float32],
        [pl.UInt64, pl.Int64, pl.Float64],
        [pl.UInt128, pl.Int128],
    ],
)
def test_reinterpret_numeric_dtype_13659(compatible_set: list[pl.DataType]) -> None:
    for source_dtype, target_dtype in permutations(compatible_set, 2):
        q = (
            pl.DataFrame({"a": pl.Series([0, 1, 2]).cast(source_dtype)})
            .lazy()
            .select(pl.col("a").reinterpret(dtype=target_dtype))
        )

        assert q.collect_schema().dtypes() == [target_dtype]

        expect = (
            pl.DataFrame({"a": pl.Series([0, 1, 2]).cast(target_dtype)})
            if source_dtype.is_integer() and target_dtype.is_integer()
            else pl.DataFrame(
                {
                    "a": pl.Series([0, 1, 2])
                    .cast(source_dtype)
                    .to_numpy()
                    .view(pl.Series([1]).cast(target_dtype).to_numpy().dtype)
                }
            )
        )

        assert_frame_equal(q.collect(), expect)


def test_reinterpret_errors_13659() -> None:
    with pytest.raises(
        ValueError,
        match="reinterpret requires exactly one of `signed` or `dtype` to be specified",
    ):
        pl.element().reinterpret()

    q = pl.LazyFrame(schema={"a": pl.String}).select(
        pl.first().reinterpret(dtype=pl.Int8)
    )

    with pytest.raises(
        InvalidOperationError,
        match="cannot reinterpret non-numeric input dtype 'String'",
    ):
        q.collect_schema()

    q = pl.LazyFrame(schema={"a": pl.Int8}).select(
        pl.first().reinterpret(dtype=pl.Int16)
    )

    with pytest.raises(
        InvalidOperationError,
        match="cannot reinterpret from Int8 to Int16",
    ):
        q.collect_schema()


@pytest.mark.parametrize(("precision", "scale"), [(10, 2), (38, 0), (38, 9)])
def test_reinterpret_int128_decimal(precision: int, scale: int) -> None:
    bound = 10**precision - 1
    s = pl.Series("a", [-bound, -1, None, 0, bound], dtype=pl.Int128)
    dtype = pl.Decimal(precision, scale)

    out = s.to_frame().lazy().select(pl.col.a.reinterpret(dtype=dtype)).collect()
    assert out.schema == {"a": dtype}
    assert_series_equal(out["a"].to_physical(), s)

    back = out.lazy().select(pl.col.a.reinterpret(dtype=pl.Int128)).collect()
    assert_series_equal(back["a"], s)


def test_reinterpret_decimal_int128() -> None:
    s = pl.Series("a", ["1.25", None, "-3.50"]).cast(pl.Decimal(10, 2))
    out = s.to_frame().lazy().select(pl.col.a.reinterpret(dtype=pl.Int128)).collect()
    assert_series_equal(out["a"], pl.Series("a", [125, None, -350], dtype=pl.Int128))


@pytest.mark.parametrize(
    ("precision", "value"),
    [(10, 10**10), (10, -(10**10)), (38, 2**127 - 1), (38, -(2**127))],
)
def test_reinterpret_int128_decimal_out_of_range(precision: int, value: int) -> None:
    q = (
        pl.Series("a", [0, value, None], dtype=pl.Int128)
        .to_frame()
        .lazy()
        .select(pl.col.a.reinterpret(dtype=pl.Decimal(precision, 0)))
    )
    with pytest.raises(ComputeError, match=f"decimal precision {precision} can't fit"):
        q.collect()


def test_append_no_upcast_27345() -> None:
    with pytest.raises(pl.exceptions.SchemaError):
        pl.select(pl.lit("Bob").append(1, upcast=False))


@pytest.mark.parametrize(
    ("name", "msg"),
    [("from_json", "use `Expr.deserialize` instead")],
)
def test_expr_removed_classmethods(name: str, msg: str) -> None:
    with pytest.raises(AttributeRemovedError, match=re.escape(msg)):
        getattr(pl.Expr, name)


@pytest.mark.parametrize(
    ("name", "msg"),
    [
        ("register_plugin", "use `polars.plugins.register_plugin_function` instead"),
        ("shrink_dtype", "use `Series.shrink_dtype` instead"),
        ("where", "use `filter` instead"),
        ("agg_groups", "use `df.with_row_index().group_by(...).agg(pl.col('index'))`"),
        ("flatten", "use `Expr.list.explode(keep_nulls=False, empty_as_null=False)`"),
        ("rechunk", "Use `df.rechunk()` after collecting the results instead."),
    ],
)
def test_removed_methods(name: str, msg: str) -> None:
    with pytest.raises(AttributeRemovedError, match=re.escape(msg)):
        getattr(pl.col("a"), name)


def test_removed_to_struct_parameters() -> None:
    upper_bound_msg = (
        "Pass the field names explicitly via `fields` instead, e.g."
        ' `fields=[f"field_{i}" for i in range(upper_bound)]`.'
    )
    n_field_strategy_msg = "Pass the field names explicitly via `fields`."

    expr = pl.col("a").list
    with pytest.raises(ArgumentRemovedError, match=re.escape(upper_bound_msg)):
        expr.to_struct(upper_bound=2)  # type: ignore[call-arg]
    with pytest.raises(ArgumentRemovedError, match=re.escape(n_field_strategy_msg)):
        expr.to_struct(n_field_strategy="max_width")  # type: ignore[call-arg]

    series = pl.Series("a", [[1, 2]]).list
    with pytest.raises(ArgumentRemovedError, match=re.escape(upper_bound_msg)):
        series.to_struct(upper_bound=2)  # type: ignore[call-arg]
