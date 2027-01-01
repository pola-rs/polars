from __future__ import annotations

import io
import itertools
import operator
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN
from decimal import Decimal as D
from fractions import Fraction
from math import ceil, floor
from random import Random, choice, randrange, seed
from typing import TYPE_CHECKING, Literal, NamedTuple

import pyarrow as pa
import pytest

import polars as pl
from polars.exceptions import ComputeError, InvalidOperationError
from polars.testing import assert_frame_equal, assert_series_equal

if TYPE_CHECKING:
    from collections.abc import Callable

    from polars._typing import PolarsDataType
    from tests.conftest import PlMonkeyPatch


@pytest.fixture(scope="module")
def permutations_int_dec_none() -> list[tuple[D | int | None, ...]]:
    return list(
        itertools.permutations(
            [
                D("-0.01"),
                D("1.2345678"),
                D("500"),
                -1,
                None,
            ]
        )
    )


@pytest.mark.slow
def test_series_from_pydecimal_and_ints(
    permutations_int_dec_none: list[tuple[D | int | None, ...]],
) -> None:
    # TODO: check what happens if there are strings, floats arrow scalars in the list
    for data in permutations_int_dec_none:
        s = pl.Series("name", data, strict=False)
        assert s.dtype == pl.Decimal(scale=7)  # inferred scale = 7, precision = None
        assert s.dtype.is_decimal()
        assert s.name == "name"
        assert s.null_count() == 1
        for i, d in enumerate(data):
            assert s[i] == d
        assert s.to_list() == [D(x) if x is not None else None for x in data]


@pytest.mark.slow
def test_frame_from_pydecimal_and_ints(
    permutations_int_dec_none: list[tuple[D | int | None, ...]],
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    class X(NamedTuple):
        a: int | D | None

    @dataclass
    class Y:
        a: int | D | None

    for data in permutations_int_dec_none:
        row_data = [(d,) for d in data]
        for cls in (X, Y):
            for ctor in (pl.DataFrame, pl.from_records):
                df = ctor(data=list(map(cls, data)))
                assert df.schema == {
                    "a": pl.Decimal(scale=7),
                }
                assert df.rows() == row_data


@pytest.mark.parametrize(
    ("input", "trim_zeros", "expected"),
    [
        ("0.00", True, "0"),
        ("0.00", False, "0.00"),
        ("-1", True, "-1"),
        ("-1.000000000000000000000000000", False, "-1.000000000000000000000000000"),
        ("0.0100", True, "0.01"),
        ("0.0100", False, "0.0100"),
        ("0.010000000000000000000000000", False, "0.010000000000000000000000000"),
        ("-1.123801239123981293891283123", True, "-1.123801239123981293891283123"),
        (
            "12345678901.234567890123458390192857685",
            True,
            "12345678901.234567890123458390192857685",
        ),
        (
            "-99999999999.999999999999999999999999999",
            True,
            "-99999999999.999999999999999999999999999",
        ),
    ],
)
def test_decimal_format(input: str, trim_zeros: bool, expected: str) -> None:
    with pl.Config(trim_decimal_zeros=trim_zeros):
        series = pl.Series([input]).str.to_decimal()
        formatted = str(series).split("\n")[-2].strip()
        assert formatted == expected


def test_init_decimal_dtype() -> None:
    s = pl.Series(
        "a", [D("-0.01"), D("1.2345678"), D("500")], dtype=pl.Decimal, strict=False
    )
    assert s.dtype.is_numeric()

    df = pl.DataFrame(
        {"a": [D("-0.01"), D("1.2345678"), D("500")]},
        schema={"a": pl.Decimal},
        strict=False,
    )
    assert df["a"].dtype.is_numeric()


def test_decimal_convert_to_float_by_schema() -> None:
    # Column Based
    df = pl.DataFrame(
        {"a": [D("1"), D("2.55"), D("45.000"), D("10.0")]}, schema={"a": pl.Float64}
    )
    expected = pl.DataFrame({"a": [1.0, 2.55, 45.0, 10.0]})
    assert_frame_equal(df, expected)

    # Row Based
    df = pl.DataFrame(
        [[D("1"), D("2.55"), D("45.000"), D("10.0")]], schema={"a": pl.Float64}
    )
    expected = pl.DataFrame({"a": [1.0, 2.55, 45.0, 10.0]})
    assert_frame_equal(df, expected)


def test_df_constructor_convert_decimal_to_float_9873() -> None:
    result = pl.DataFrame(
        [[D("45.0000")], [D("45.0000")]], schema={"a": pl.Float64}, orient="row"
    )
    expected = pl.DataFrame({"a": [45.0, 45.0]})
    assert_frame_equal(result, expected)


def test_decimal_cast() -> None:
    df = pl.DataFrame(
        {
            "decimals": [D("2"), D("2"), D("-1.5")],
        },
        strict=False,
    )

    result = df.with_columns(pl.col("decimals").cast(pl.Float32).alias("b2"))
    expected = {"decimals": [D("2"), D("2"), D("-1.5")], "b2": [2.0, 2.0, -1.5]}
    assert result.to_dict(as_series=False) == expected


def test_decimal_cast_to_int_truncates_24841() -> None:
    s = pl.Series(
        ["1.5", "2.5", "10.51", "-1.5", "-10.99", "0.999999999"],
        dtype=pl.Decimal(38, 9),
    )
    expected = [1, 2, 10, -1, -10, 0]
    assert s.cast(pl.Int64).to_list() == expected
    assert [pl.select(pl.lit(v).cast(pl.Int64)).item() for v in s] == expected


@pytest.mark.parametrize(
    ("scale", "cases"),
    [
        (
            1,
            [
                ("0.5", 0),
                ("-0.5", 0),
                ("1.5", 1),
                ("-1.5", -1),
                ("9999999999999999999999999999999999999.9", 10**37 - 1),
                ("-9999999999999999999999999999999999999.9", -(10**37) + 1),
            ],
        ),
        (
            9,
            [
                ("0.5", 0),
                ("-0.5", 0),
                ("2.5", 2),
                ("-2.5", -2),
                ("0.999999999", 0),
                ("-0.999999999", 0),
                ("1.000000001", 1),
                ("-1.000000001", -1),
                ("9.999999999", 9),
                ("-9.999999999", -9),
                ("10.000000000", 10),
                ("-10.000000000", -10),
                ("18446744073.709551615", 18446744073),
                ("18446744073.709551616", 18446744073),
                ("-18446744073.709551616", -18446744073),
                ("99999999999999999999999999999.999999999", 10**29 - 1),
                ("-99999999999999999999999999999.999999999", -(10**29) + 1),
            ],
        ),
        (
            19,
            [
                ("0.5", 0),
                ("-0.5", 0),
                ("1.9999999999999999999", 1),
                ("-1.9999999999999999999", -1),
                ("2.0000000000000000000", 2),
                ("-2.0000000000000000000", -2),
                ("1.8446744073709551616", 1),
                ("9999999999999999999.9999999999999999999", 10**19 - 1),
                ("-9999999999999999999.9999999999999999999", -(10**19) + 1),
            ],
        ),
        (
            20,
            [
                ("0.5", 0),
                ("-0.5", 0),
                ("1.5", 1),
                ("-1.5", -1),
                ("0.99999999999999999999", 0),
                ("-0.99999999999999999999", 0),
                ("1.00000000000000000001", 1),
                ("-1.00000000000000000001", -1),
                ("999999999999999999.99999999999999999999", 10**18 - 1),
                ("-999999999999999999.99999999999999999999", -(10**18) + 1),
            ],
        ),
        (
            38,
            [
                ("0.5", 0),
                ("-0.5", 0),
                ("0.99999999999999999999999999999999999999", 0),
                ("-0.99999999999999999999999999999999999999", 0),
            ],
        ),
    ],
)
def test_decimal_cast_to_int_truncation_boundaries(
    scale: int, cases: list[tuple[str, int]]
) -> None:
    dtype = pl.Decimal(38, scale)
    s = pl.Series([v for v, _ in cases], dtype=dtype)
    expected = [e for _, e in cases]
    assert s.cast(pl.Int128).to_list() == expected
    assert [
        pl.select(pl.lit(v, dtype=dtype).cast(pl.Int128)).item() for v in s
    ] == expected


def test_decimal_cast_no_scale() -> None:
    with pytest.raises(TypeError):
        pl.Series().cast(pl.Decimal)


def test_decimal_scale_precision_roundtrip(plmonkeypatch: PlMonkeyPatch) -> None:
    assert pl.from_arrow(pl.Series("dec", [D("10.0")]).to_arrow()).item() == D("10.0")


def test_string_to_decimal() -> None:
    values = [
        "40.12",
        "3420.13",
        "120134.19",
        "3212.98",
        "12.90",
        "143.09",
        "143.9",
        "-62.44",
    ]

    s = pl.Series(values).str.to_decimal()
    assert s.dtype == pl.Decimal(precision=8, scale=2)

    assert s.to_list() == [D(v) for v in values]


def test_read_csv_decimal(plmonkeypatch: PlMonkeyPatch) -> None:
    csv = """a,b
123.12,a
1.1,a
0.01,a"""

    df = pl.read_csv(csv.encode(), schema_overrides={"a": pl.Decimal(scale=2)})
    assert df.dtypes == [pl.Decimal(scale=2), pl.String]
    assert df["a"].to_list() == [
        D("123.12"),
        D("1.10"),
        D("0.01"),
    ]


def test_decimal_eq_number() -> None:
    a = pl.Series([D("1.5"), D("22.25"), D("10.0")], dtype=pl.Decimal, strict=False)
    assert_series_equal(a == 1, pl.Series([False, False, False]))
    assert_series_equal(a == 1.5, pl.Series([True, False, False]))
    assert_series_equal(a == D("1.5"), pl.Series([True, False, False]))
    assert_series_equal(a == D("1E+1"), pl.Series([False, False, True]))
    assert_series_equal(a == pl.Series([D("1.5")]), pl.Series([True, False, False]))


@pytest.mark.parametrize(
    ("op", "expected"),
    [
        (operator.le, pl.Series([None, True, True, True, True, True])),
        (operator.lt, pl.Series([None, False, False, False, True, True])),
        (operator.ge, pl.Series([None, True, True, True, False, False])),
        (operator.gt, pl.Series([None, False, False, False, False, False])),
    ],
)
def test_decimal_compare(
    op: Callable[[pl.Series, pl.Series], pl.Series], expected: pl.Series
) -> None:
    s = pl.Series(
        [None, D("1.2"), D("2.13"), D("4.99"), D("2.13"), D("1.2")],
        dtype=pl.Decimal,
        strict=False,
    )
    s2 = pl.Series(
        [None, D("1.200"), D("2.13"), D("4.99"), D("4.99"), D("2.13")], strict=False
    )

    assert_series_equal(op(s, s2), expected)


def test_decimal_arithmetic() -> None:
    dt = pl.Decimal(20, 10)
    df = pl.DataFrame(
        {
            "a": [D("0.1"), D("10.1"), D("100.01")],
            "b": [D("20.1"), D("10.19"), D("39.21")],
        },
        strict=False,
        schema={"a": dt, "b": dt},
    )

    out = df.select(
        out1=pl.col("a") + pl.col("b"),
        out2=pl.col("a") - pl.col("b"),
        out3=pl.col("a") * pl.col("b"),
        out4=pl.col("a") / pl.col("b"),
    )
    assert all(dt == pl.Decimal(38, 10) for dt in out.dtypes)

    assert out.to_dict(as_series=False) == {
        "out1": [D("20.2"), D("20.29"), D("139.22")],
        "out2": [D("-20.0"), D("-0.09"), D("60.80")],
        "out3": [D("2.01"), D("102.919"), D("3921.3921")],
        "out4": [D("0.0049751244"), D("0.9911678116"), D("2.5506248406")],
    }


def test_decimal_arithmetic_literal() -> None:
    dt = pl.Decimal(20, 10)
    df = pl.DataFrame(
        {
            "a": [D("0.1"), D("10.1"), D("100.01")],
            "b": [D("20.1"), D("10.19"), D("39.21")],
            "c": [D("412.1023"), D("2349"), D("0")],
        },
        strict=False,
        schema={"a": dt, "b": dt, "c": dt},
    )

    out = df.select(i=pl.col.a * 10, f=pl.col.b + 0.25, d=pl.col.c / D("3"))
    expected = pl.DataFrame(
        {
            "i": [D("1"), D("101"), D("1000.1")],
            "f": [20.35, 10.44, 39.46],
            "d": ["137.3674333333333333333333333", "783", "0"],
        },
        schema={"i": pl.Decimal(38, 10), "f": pl.Float64, "d": pl.Decimal(38, 10)},
    )
    assert_frame_equal(out, expected)


def test_decimal_series_value_arithmetic() -> None:
    s = pl.Series([D("0.10"), D("10.10"), D("100.01")])
    assert s.dtype == pl.Decimal(scale=2)

    out1 = s + 10
    out2 = s + D("10")
    out3 = s + D("10.0001")
    out4 = s * 2 / 3
    out5 = s / D("1.5")
    out6 = s - 5

    assert out1.dtype == pl.Decimal(scale=2)
    assert out2.dtype == pl.Decimal(scale=2)
    assert out3.dtype == pl.Decimal(scale=4)
    assert out4.dtype == pl.Decimal(scale=2)
    assert out5.dtype == pl.Decimal(scale=2)
    assert out6.dtype == pl.Decimal(scale=2)

    assert out1.to_list() == [D("10.1"), D("20.1"), D("110.01")]
    assert out2.to_list() == [D("10.1"), D("20.1"), D("110.01")]
    assert out3.to_list() == [D("10.1001"), D("20.1001"), D("110.0101")]
    assert out4.to_list() == [
        D("0.07"),
        D("6.73"),
        D("66.67"),
    ]  # TODO: do we want floor instead of round?
    assert out5.to_list() == [D("0.07"), D("6.73"), D("66.67")]
    assert out6.to_list() == [D("-4.9"), D("5.1"), D("95.01")]


def test_decimal_aggregations() -> None:
    df = pl.DataFrame(
        {
            "g": [1, 1, 2, 2],
            "a": [D("0.1"), D("10.1"), D("100.01"), D("9000.12")],
        },
        strict=False,
    )

    assert df.group_by("g").agg("a").sort("g").to_dict(as_series=False) == {
        "g": [1, 2],
        "a": [[D("0.1"), D("10.1")], [D("100.01"), D("9000.12")]],
    }

    result = df.group_by("g", maintain_order=True).agg(
        sum=pl.sum("a"),
        min=pl.min("a"),
        max=pl.max("a"),
        mean=pl.mean("a"),
        median=pl.median("a"),
    )
    expected = pl.DataFrame(
        {
            "g": [1, 2],
            "sum": [D("10.20"), D("9100.13")],
            "min": [D("0.10"), D("100.01")],
            "max": [D("10.10"), D("9000.12")],
            "mean": [5.1, 4550.065],
            "median": [5.1, 4550.065],
        }
    )
    assert_frame_equal(result, expected)

    res = df.select(
        sum=pl.sum("a"),
        min=pl.min("a"),
        max=pl.max("a"),
        mean=pl.mean("a"),
        median=pl.median("a"),
    )
    expected = pl.DataFrame(
        {
            "sum": [D("9110.33")],
            "min": [D("0.10")],
            "max": [D("9000.12")],
            "mean": [2277.5825],
            "median": [55.055],
        }
    )
    assert_frame_equal(res, expected)

    description = pl.DataFrame(
        {
            "statistic": [
                "count",
                "null_count",
                "mean",
                "std",
                "min",
                "25%",
                "50%",
                "75%",
                "max",
            ],
            "g": [4.0, 0.0, 1.5, 0.5773502691896257, 1.0, 1.0, 2.0, 2.0, 2.0],
            "a": [
                4.0,
                0.0,
                2277.5825,
                4481.916846516863,
                0.1,
                10.1,
                100.01,
                100.01,
                9000.12,
            ],
        }
    )
    assert_frame_equal(df.describe(), description)


def test_decimal_mean_engine_consistency() -> None:
    # Scaling by `1 / 10**scale` rounds the reciprocal first, so it must not be used.
    df = pl.DataFrame({"a": pl.Series([D("0.1"), D("0.2")], dtype=pl.Decimal(38, 18))})

    assert df.select(pl.col("a").mean()).item() == 0.15
    assert df.group_by(pl.lit(1)).agg(pl.col("a").mean())["a"].item() == 0.15


def test_decimal_cumulative_aggregations() -> None:
    df = pl.Series("a", [D("2.2"), D("1.1"), D("3.3")]).to_frame()
    result = df.select(
        pl.col("a").cum_sum().alias("cum_sum"),
        pl.col("a").cum_min().alias("cum_min"),
        pl.col("a").cum_max().alias("cum_max"),
    )
    expected = pl.DataFrame(
        {
            "cum_sum": [D("2.2"), D("3.3"), D("6.6")],
            "cum_min": [D("2.2"), D("1.1"), D("1.1")],
            "cum_max": [D("2.2"), D("2.2"), D("3.3")],
        }
    )
    assert_frame_equal(result, expected)


def test_decimal_cumulative_aggregations_reverse() -> None:
    df = pl.Series("a", [D("1.25"), D("2.50"), None]).to_frame()
    result = df.select(
        pl.col("a").cum_sum(reverse=True).alias("cum_sum"),
        pl.col("a").cum_min(reverse=True).alias("cum_min"),
        pl.col("a").cum_max(reverse=True).alias("cum_max"),
    )
    expected = pl.DataFrame(
        {
            "cum_sum": [D("3.75"), D("2.50"), None],
            "cum_min": [D("1.25"), D("2.50"), None],
            "cum_max": [D("2.50"), D("2.50"), None],
        }
    )
    assert_frame_equal(result, expected)


def test_decimal_df_vertical_sum() -> None:
    df = pl.DataFrame({"a": [D("1.1"), D("2.2")]})
    expected = pl.DataFrame({"a": [D("3.3")]})

    assert_frame_equal(df.sum(), expected)


def test_decimal_df_vertical_agg() -> None:
    df = pl.DataFrame({"a": [D("1.0"), D("2.0"), D("3.0")]})
    expected_min = pl.DataFrame({"a": [D("1.0")]})
    expected_max = pl.DataFrame({"a": [D("3.0")]})
    assert_frame_equal(df.min(), expected_min)
    assert_frame_equal(df.max(), expected_max)


def test_decimal_in_filter() -> None:
    df = pl.DataFrame(
        {
            "foo": [1, 2, 3],
            "bar": ["6", "7", "8"],
        }
    )
    df = df.with_columns(pl.col("bar").cast(pl.Decimal(scale=0)))
    assert df.filter(pl.col("foo") > 1).to_dict(as_series=False) == {
        "foo": [2, 3],
        "bar": [D("7"), D("8")],
    }


def test_decimal_sort() -> None:
    df = pl.DataFrame(
        {
            "foo": [1, 2, 3],
            "bar": [D("3.4"), D("2.1"), D("4.5")],
            "baz": [1, 1, 2],
        }
    )
    assert df.sort("bar").to_dict(as_series=False) == {
        "foo": [2, 1, 3],
        "bar": [D("2.1"), D("3.4"), D("4.5")],
        "baz": [1, 1, 2],
    }
    assert df.sort(["bar", "foo"]).to_dict(as_series=False) == {
        "foo": [2, 1, 3],
        "bar": [D("2.1"), D("3.4"), D("4.5")],
        "baz": [1, 1, 2],
    }
    assert df.sort(["foo", "bar"]).to_dict(as_series=False) == {
        "foo": [1, 2, 3],
        "bar": [D("3.4"), D("2.1"), D("4.5")],
        "baz": [1, 1, 2],
    }

    assert df.select([pl.col("foo").sort_by("bar", descending=True).alias("s1")])[
        "s1"
    ].to_list() == [3, 1, 2]
    assert df.select([pl.col("foo").sort_by(["baz", "bar"]).alias("s2")])[
        "s2"
    ].to_list() == [2, 1, 3]


def test_decimal_unique() -> None:
    df = pl.DataFrame(
        {
            "foo": [1, 1, 2],
            "bar": [D("3.4"), D("3.4"), D("4.5")],
        }
    )
    assert df.unique().sort("bar").to_dict(as_series=False) == {
        "foo": [1, 2],
        "bar": [D("3.4"), D("4.5")],
    }


def test_decimal_write_parquet_12375() -> None:
    df = pl.DataFrame(
        {
            "hi": [True, False, True, False],
            "bye": [D(1), D(2), D(3), D(47283957238957239875)],
        },
    )
    assert df["bye"].dtype == pl.Decimal

    f = io.BytesIO()
    df.write_parquet(f)


def test_decimal_list_get_13847() -> None:
    df = pl.DataFrame({"a": [[D("1.1"), D("1.2")], [D("2.1")]]})
    out = df.select(pl.col("a").list.get(0))
    expected = pl.DataFrame({"a": [D("1.1"), D("2.1")]})
    assert_frame_equal(out, expected)


def test_decimal_explode() -> None:
    nested_decimal_df = pl.DataFrame(
        {
            "bar": [[D("3.4"), D("3.4")], [D("4.5")]],
        }
    )
    df = nested_decimal_df.explode("bar")
    expected_df = pl.DataFrame(
        {
            "bar": [D("3.4"), D("3.4"), D("4.5")],
        }
    )
    assert_frame_equal(df, expected_df)

    # test group-by head #15330
    df = pl.DataFrame(
        {
            "foo": [1, 1, 2],
            "bar": [D("3.4"), D("3.4"), D("4.5")],
        }
    )
    head_df = df.group_by("foo", maintain_order=True).head(1)
    expected_df = pl.DataFrame({"foo": [1, 2], "bar": [D("3.4"), D("4.5")]})
    assert_frame_equal(head_df, expected_df)


def test_decimal_streaming() -> None:
    seed(1)
    scale = D("1e18")
    data = [
        {"group": choice("abc"), "value": randrange(10**32) / scale} for _ in range(20)
    ]
    lf = pl.LazyFrame(data, schema_overrides={"value": pl.Decimal(scale=18)})
    assert lf.group_by("group").agg(pl.sum("value")).collect(engine="streaming").sort(
        "group"
    ).to_dict(as_series=False) == {
        "group": ["a", "b", "c"],
        "value": [
            D("244215083629512.120161049441284000"),
            D("510640422312378.070344831471216000"),
            D("161102921617598.363263936811563000"),
        ],
    }


def test_decimal_supertype() -> None:
    q = pl.LazyFrame([0.12345678]).select(
        pl.col("column_0").cast(pl.Decimal(scale=6)) * 1
    )
    assert q.collect().dtypes[0].is_decimal()


def test_decimal_raise_oob_precision() -> None:
    df = pl.DataFrame({"a": [1.0]})
    # max precision is 38.
    with pytest.raises(pl.exceptions.InvalidOperationError):
        df.select(b=pl.col("a").cast(pl.Decimal(76, 38)))


def test_decimal_dynamic_float_st() -> None:
    assert pl.LazyFrame({"a": [D("2.0"), D("0.5")]}).filter(
        pl.col("a").is_between(0.45, 0.9)
    ).collect().to_dict(as_series=False) == {"a": [D("0.5")]}


def test_decimal_strict_scale_inference_17770() -> None:
    values = [D("0.1"), D("0.10"), D("1.0121")]
    s = pl.Series(values, strict=True)
    assert s.dtype == pl.Decimal(precision=None, scale=4)
    assert s.to_list() == values


def test_decimal_round() -> None:
    dtype = pl.Decimal(3, 2)
    values = [D(f"{float(v) / 100.0:.02f}") for v in range(-150, 250, 1)]
    i_s = pl.Series("a", values, dtype)

    # rounding widens the precision by one for the carry (9.5 -> 10.0)
    rounded = pl.Decimal(4, 2)
    floor_s = pl.Series("a", [floor(v) for v in values], rounded)
    ceil_s = pl.Series("a", [ceil(v) for v in values], rounded)

    assert_series_equal(i_s.floor(), floor_s)
    assert_series_equal(i_s.ceil(), ceil_s)

    for decimals in range(10):
        got_s = i_s.round(decimals)
        out_dtype = rounded if decimals < 2 else dtype
        expected_s = pl.Series("a", [round(v, decimals) for v in values], out_dtype)

        assert_series_equal(got_s, expected_s)


@pytest.mark.parametrize(
    ("decimals", "expected_values"),
    [
        (0, ["-3", "-2", "-1", "0", "0", "0", "1"]),
        (1, ["-3.9", "-2.5", "-1.2", "0.0", "0.0", "0.1", "1.9"]),
        (2, ["-3.99", "-2.50", "-1.23", "0.00", "0.00", "0.12", "1.99"]),
        (3, ["-3.999", "-2.505", "-1.234", "0.000", "0.000", "0.123", "1.999"]),
        (4, None),  # eg: `truncate(n)` for n >= scale should return the same value
        (5, None),
    ],
)
def test_decimal_truncate(decimals: int, expected_values: list[str] | None) -> None:
    dtype = pl.Decimal(10, 4)
    s = pl.Series(
        "srs",
        values=[
            D("-3.9999"),
            D("-2.5050"),
            D("-1.2345"),
            D("-0.0001"),
            D("0.0001"),
            D("0.1234"),
            D("1.9999"),
        ],
        dtype=dtype,
    )
    expected_series = (
        s
        if (expected_values is None)
        else pl.Series("srs", values=[D(v) for v in expected_values], dtype=dtype)
    )
    assert_series_equal(expected_series, s.truncate(decimals))


def test_decimal_arithmetic_schema() -> None:
    q = pl.LazyFrame({"x": [1.0]}, schema={"x": pl.Decimal(15, 2)})

    q1 = q.select(pl.col.x * pl.col.x)
    assert q1.collect_schema() == q1.collect().schema
    q1 = q.select(pl.col.x / pl.col.x)
    assert q1.collect_schema() == q1.collect().schema
    q1 = q.select(pl.col.x - pl.col.x)
    assert q1.collect_schema() == q1.collect().schema
    q1 = q.select(pl.col.x + pl.col.x)
    assert q1.collect_schema() == q1.collect().schema


def test_decimal_arithmetic_schema_float_20369() -> None:
    s = pl.Series("x", [1.0], dtype=pl.Decimal(15, 6))
    assert_series_equal((s - 1.0), pl.Series("x", [0.0]))
    assert_series_equal((3.0 - s), pl.Series("literal", [2.0]))
    assert_series_equal((3.0 / s), pl.Series("literal", [3.0]))
    assert_series_equal((s / 3.0), pl.Series("x", [0.333333]))

    assert_series_equal((s + 1.0), pl.Series("x", [2.0]))
    assert_series_equal((1.0 + s), pl.Series("literal", [2.0]))
    assert_series_equal((s * 1.0), pl.Series("x", [1.0]))
    assert_series_equal((1.0 * s), pl.Series("literal", [1.0]))


def test_decimal_arithmetic_schema_int() -> None:
    s = pl.Series("x", [1.0], dtype=pl.Decimal(15, 6))
    assert_series_equal((s - 1), pl.Series("x", [0.0], dtype=pl.Decimal(38, 6)))
    assert_series_equal((3 - s), pl.Series("literal", [2.0], dtype=pl.Decimal(38, 6)))
    assert_series_equal((3 / s), pl.Series("literal", [3.0], dtype=pl.Decimal(38, 6)))
    assert_series_equal((s / 3), pl.Series("x", [0.333333], dtype=pl.Decimal(38, 6)))

    assert_series_equal((s + 1), pl.Series("x", [2.0], dtype=pl.Decimal(38, 6)))
    assert_series_equal((1 + s), pl.Series("literal", [2.0], dtype=pl.Decimal(38, 6)))
    assert_series_equal((s * 1), pl.Series("x", [1.0], dtype=pl.Decimal(38, 6)))
    assert_series_equal((1 * s), pl.Series("literal", [1.0], dtype=pl.Decimal(38, 6)))


@pytest.mark.parametrize(
    "int_dtype",
    [pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt32],
)
def test_decimal_truediv_int_schema_29105(int_dtype: PolarsDataType) -> None:
    lf = pl.LazyFrame({"i": [1]}, schema={"i": int_dtype}).with_columns(
        d=pl.lit(1).cast(pl.Decimal(18, 4))
    )

    for expr, name in (
        (pl.col("i") / pl.col("d"), "i"),
        (pl.col("d") / pl.col("i"), "d"),
    ):
        q = lf.select(expr)
        schema = q.collect_schema()
        assert schema == q.collect().schema
        assert schema[name] == pl.Decimal(38, 4)


@pytest.mark.parametrize(
    "int_dtype",
    [pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt32],
)
@pytest.mark.parametrize("op", [operator.add, operator.sub, operator.mul])
def test_decimal_arithmetic_int_schema_29104(
    int_dtype: PolarsDataType, op: Callable[[pl.Expr, pl.Expr], pl.Expr]
) -> None:
    lf = pl.LazyFrame({"i": [1]}, schema={"i": int_dtype}).with_columns(
        d=pl.lit(1).cast(pl.Decimal(18, 4))
    )

    for expr, name in (
        (op(pl.col("i"), pl.col("d")), "i"),
        (op(pl.col("d"), pl.col("i")), "d"),
    ):
        q = lf.select(expr)
        schema = q.collect_schema()
        assert schema == q.collect().schema
        assert schema[name] == pl.Decimal(38, 4)


def test_decimal_horizontal_20482() -> None:
    b = pl.LazyFrame(
        {
            "a": [D("123.000000"), D("234.000000")],
            "b": [D("123.000000"), D("234.000000")],
        },
        schema={
            "a": pl.Decimal(18, 6),
            "b": pl.Decimal(18, 6),
        },
    )

    assert (
        b.select(
            min=pl.min_horizontal(pl.col("a"), pl.col("b")),
            max=pl.max_horizontal(pl.col("a"), pl.col("b")),
            sum=pl.sum_horizontal(pl.col("a"), pl.col("b")),
        ).collect()
    ).to_dict(as_series=False) == {
        "min": [D("123.000000"), D("234.000000")],
        "max": [D("123.000000"), D("234.000000")],
        "sum": [D("246.000000"), D("468.000000")],
    }


def test_decimal_horizontal_different_scales_16296() -> None:
    df = pl.DataFrame(
        {
            "a": [D("1.111")],
            "b": [D("2.22")],
            "c": [D("3.3")],
        },
        schema={
            "a": pl.Decimal(18, 3),
            "b": pl.Decimal(18, 2),
            "c": pl.Decimal(18, 1),
        },
    )

    assert (
        df.select(
            min=pl.min_horizontal(pl.col("a", "b", "c")),
            max=pl.max_horizontal(pl.col("a", "b", "c")),
            sum=pl.sum_horizontal(pl.col("a", "b", "c")),
        )
    ).to_dict(as_series=False) == {
        "min": [D("1.111")],
        "max": [D("3.300")],
        "sum": [D("6.631")],
    }


def test_shift_over_12957() -> None:
    df = pl.DataFrame(
        {
            "a": [1, 1, 2, 2],
            "b": [D("1.1"), D("1.1"), D("2.2"), D("2.2")],
        }
    )
    result = df.select(
        x=pl.col("b").shift(1).over("a"),
        y=pl.col("a").shift(1).over("b"),
    )
    assert result["x"].to_list() == [None, D("1.1"), None, D("2.2")]
    assert result["y"].to_list() == [None, 1, None, 2]


def test_fill_null() -> None:
    s = pl.Series("a", [D("1.2"), None, D("1.4")])

    assert s.fill_null(D("0.0")).to_list() == [D("1.2"), D("0.0"), D("1.4")]
    assert s.fill_null(strategy="zero").to_list() == [D("1.2"), D("0.0"), D("1.4")]
    assert s.fill_null(strategy="max").to_list() == [D("1.2"), D("1.4"), D("1.4")]
    assert s.fill_null(strategy="min").to_list() == [D("1.2"), D("1.2"), D("1.4")]
    assert s.fill_null(strategy="one").to_list() == [D("1.2"), D("1.0"), D("1.4")]
    assert s.fill_null(strategy="forward").to_list() == [D("1.2"), D("1.2"), D("1.4")]
    assert s.fill_null(strategy="backward").to_list() == [D("1.2"), D("1.4"), D("1.4")]
    assert s.fill_null(strategy="mean").to_list() == [D("1.2"), D("1.3"), D("1.4")]


def test_unique() -> None:
    ser = pl.Series([D("1.1"), D("1.1"), D("2.2")])
    uniq = pl.Series([D("1.1"), D("2.2")])

    assert_series_equal(ser.unique(maintain_order=False), uniq, check_order=False)
    assert_series_equal(ser.unique(maintain_order=True), uniq)
    assert ser.n_unique() == 2
    assert ser.arg_unique().to_list() == [0, 2]


def test_groupby_agg_single_element_11232() -> None:
    data = {"g": [-1], "decimal": [-1]}
    schema = {"g": pl.Int64(), "decimal": pl.Decimal(38, 0)}
    result = (
        pl.LazyFrame(data, schema=schema)
        .group_by("g", maintain_order=True)
        .agg(pl.col("decimal").min())
        .collect()
    )
    expected = pl.DataFrame(data, schema=schema)
    assert_frame_equal(result, expected)


def test_decimal_from_large_ints_9084() -> None:
    numbers = [2963091539321097135000000000, 25658709114149718824803874]
    s = pl.Series(numbers, dtype=pl.Decimal(38, 0))
    assert s.to_list() == [D(n) for n in numbers]


def test_cast_float_to_decimal_12775() -> None:
    s = pl.Series([1.5])
    assert s.cast(pl.Decimal(scale=0)).to_list() == [D("2")]
    assert s.cast(pl.Decimal(scale=1)).to_list() == [D("1.5")]


def test_decimal_min_over_21096() -> None:
    df = pl.Series("x", [1, 2], pl.Decimal(scale=2)).to_frame()
    result = df.select(pl.col("x").min().over("x"))
    assert result["x"].to_list() == [D("1.00"), D("2.00")]


def test_decimal32_decimal64_22946() -> None:
    tbl = pa.Table.from_pydict(
        mapping={
            "colx": [D("100.1"), D("200.2"), D("300.3")],
            "coly": [D("400.4"), D("500.5"), D("600.6")],
        },
        schema=pa.schema(
            [
                ("colx", pa.decimal32(4, 1)),  # << note: decimal32
                ("coly", pa.decimal64(4, 1)),  # << note: decimal64
            ]
        ),
    )

    assert_frame_equal(
        pl.DataFrame(tbl),
        pl.DataFrame(
            [
                pl.Series(
                    "colx", [D("100.1"), D("200.2"), D("300.3")], pl.Decimal(4, 1)
                ),
                pl.Series(
                    "coly", [D("400.4"), D("500.5"), D("600.6")], pl.Decimal(4, 1)
                ),
            ]
        ),
    )


def test_decimal32_decimal64_from_arrow_with_various_scales() -> None:
    # Test decimal32/64 with different precision and scale combinations
    tbl = pa.Table.from_pydict(
        mapping={
            "d32_no_frac": [D("100"), D("200"), D("300")],
            "d32_high_scale": [D("1.2345"), D("6.7890"), D("0.1111")],
            "d64_large": [D("123456.78"), D("999999.99"), D("000001.00")],
        },
        schema=pa.schema(
            [
                ("d32_no_frac", pa.decimal32(9, 0)),
                ("d32_high_scale", pa.decimal32(9, 4)),
                ("d64_large", pa.decimal64(18, 2)),
            ]
        ),
    )

    result = pl.DataFrame(tbl)
    assert result.dtypes == [pl.Decimal(9, 0), pl.Decimal(9, 4), pl.Decimal(18, 2)]
    assert result["d32_no_frac"].to_list() == [D("100"), D("200"), D("300")]
    assert result["d32_high_scale"].to_list() == [
        D("1.2345"),
        D("6.7890"),
        D("0.1111"),
    ]
    assert result["d64_large"].to_list() == [
        D("123456.78"),
        D("999999.99"),
        D("1.00"),
    ]


def test_decimal_cast_limit() -> None:
    fits = pl.Series([10**38 - 1, -(10**38 - 1)])
    assert_series_equal(fits.cast(pl.Decimal(38, 0)).cast(pl.Int128), fits)

    with pytest.raises(InvalidOperationError):
        fits.cast(pl.Decimal(39, 0))

    too_large1 = pl.Series([10**38])
    too_large2 = pl.Series([-(10**38)])
    with pytest.raises(InvalidOperationError):
        too_large1.cast(pl.Decimal(38, 0))
    with pytest.raises(InvalidOperationError):
        too_large2.cast(pl.Decimal(38, 0))


def test_decimal_agg() -> None:
    df = pl.DataFrame(
        {
            "g": [1, 1, 2, 2],
            "x": [1, 10, 100, 1000],
        }
    )
    ddf = df.with_columns(x=pl.col.x.cast(pl.Decimal(scale=3)))

    agg_exprs = {
        "min": pl.col.x.min(),
        "max": pl.col.x.max(),
        "mean": pl.col.x.mean(),
        "quantile": pl.col.x.quantile(0.4),
        "median": pl.col.x.median(),
        "sum": pl.col.x.sum(),
        "var": pl.col.x.var(),
        "std": pl.col.x.std(),
    }

    assert_frame_equal(
        df.select(**agg_exprs).cast(pl.Float64),
        ddf.select(**agg_exprs).cast(pl.Float64),
    )
    assert_frame_equal(
        df.group_by("g").agg(**agg_exprs).cast(pl.Float64),
        ddf.group_by("g").agg(**agg_exprs).cast(pl.Float64),
        check_row_order=False,
    )


def test_decimal_frame_median() -> None:
    df = pl.DataFrame({"x": [D("1.5"), D("2.5")]})
    expected = pl.DataFrame({"x": [2.0]})
    assert_frame_equal(df.median(), expected)
    assert_frame_equal(df.lazy().median().collect(), expected)


def test_string_to_decimal_combined_prec_scale_24801() -> None:
    values = ["0.01", "10.0"]
    s = pl.Series(values).str.to_decimal()
    assert s.dtype == pl.Decimal(precision=4, scale=2)
    assert s.to_list() == [D(v) for v in values]


@pytest.mark.parametrize("maintain_order", [True, False])
def test_fallible_decimal_aggregated_with_filter(maintain_order: bool) -> None:
    df = pl.DataFrame(
        {"g": [10, 10, 20, 10], "a": [D("1.0"), D("0.0"), D("2.0"), D("1.0")]}
    )
    q = (
        df.lazy()
        .group_by("g", maintain_order=maintain_order)
        .agg(div=D("1.0") / pl.col.a.filter(pl.col.a != D("0.0")))
    )
    # must not raise an error
    out = q.collect()
    expected = pl.DataFrame({"g": [10, 20], "div": [[D("1.0"), D("1.0")], [D("0.5")]]})
    assert_frame_equal(out, expected, check_row_order=maintain_order)


def test_decimal_fits_too_large() -> None:
    with pytest.raises(pl.exceptions.InvalidOperationError):
        s = pl.Series([0, 2**128 - 10], dtype=pl.UInt128).cast(pl.Decimal(38, 0))


def test_product_decimal_26721() -> None:
    df = pl.DataFrame({"x": ["1.1234", "2.2345", "0.5"]}).cast(
        pl.Decimal(precision=10, scale=5)
    )
    out = df.select(pl.col.x.product())
    expected = pl.DataFrame({"x": ["1.25512"]}).cast(pl.Decimal(precision=38, scale=5))
    assert_frame_equal(out, expected)


@pytest.mark.parametrize("engine", ["streaming", "in-memory"])
def test_decimal_sum_widens_precision_27576(
    engine: Literal["streaming", "in-memory"],
) -> None:
    df = pl.DataFrame({"v": ["99999.99", "99999.99", "1.00"]}).cast(
        pl.Decimal(precision=7, scale=2)
    )
    out = df.lazy().select(pl.col("v").sum()).collect(engine=engine)
    expected = pl.DataFrame({"v": ["200000.98"]}).cast(
        pl.Decimal(precision=38, scale=2)
    )
    assert_frame_equal(out, expected)


@pytest.mark.parametrize("engine", ["streaming", "in-memory"])
def test_decimal_sum_overflow_28585(
    engine: Literal["streaming", "in-memory"],
) -> None:
    s = pl.Series("d", [D(10**38 - 1)] * 2, dtype=pl.Decimal(38, 0))
    with pytest.raises(ComputeError, match="overflow in decimal addition in sum"):
        s.sum()
    with pytest.raises(ComputeError, match="overflow in decimal addition in sum"):
        s.to_frame().lazy().select(pl.col("d").sum()).collect(engine=engine)


@pytest.mark.parametrize("engine", ["streaming", "in-memory"])
def test_decimal_sum_past_38_digits_in_between(
    engine: Literal["streaming", "in-memory"],
) -> None:
    s = pl.Series("d", [D(6 * 10**37)] * 2 + [D(-6 * 10**37)], dtype=pl.Decimal(38, 0))
    assert s.sum() == D(6 * 10**37)
    out = s.to_frame().lazy().select(pl.col("d").sum()).collect(engine=engine)
    assert out.item() == D(6 * 10**37)


@pytest.mark.parametrize("engine", ["streaming", "in-memory"])
def test_decimal_group_by_mean_sum_past_i128(
    engine: Literal["streaming", "in-memory"],
) -> None:
    big = D(10**38 - 1)
    lf = pl.LazyFrame(
        {"g": [1, 2, 1, 2, 1], "d": [big, D(1), big, D(2), big]},
        schema={"g": pl.Int64, "d": pl.Decimal(38, 0)},
    )
    out = lf.group_by("g").agg(pl.col("d").mean()).sort("g").collect(engine=engine)
    assert out["d"].to_list() == [pytest.approx(1e38), 1.5]
    out = lf.select(pl.col("d").mean()).collect(engine=engine)
    assert out.item() == pytest.approx(3e38 / 5)

    with pytest.raises(ComputeError, match="overflow in decimal addition in sum"):
        lf.group_by("g").agg(pl.col("d").sum()).collect(engine=engine)


@pytest.mark.parametrize("engine", ["streaming", "in-memory"])
@pytest.mark.parametrize("n", [2, 3])
def test_decimal_sum_overflow_in_sorted_groups_and_windows(
    engine: Literal["streaming", "in-memory"], n: int
) -> None:
    # Two values need more than 38 digits, three also overflow an i128.
    lf = pl.LazyFrame(
        {"g": [1] * n, "i": range(n), "d": [D(10**38 - 1)] * n},
        schema={"g": pl.Int64, "i": pl.Int64, "d": pl.Decimal(38, 0)},
    ).set_sorted("g")
    total = pl.col("d").sum()
    for q in (
        lf.group_by("g").agg(total),
        lf.select(total.over("g")),
        lf.rolling("i", period=f"{n}i").agg(total),
    ):
        with pytest.raises(ComputeError, match="overflow in decimal addition in sum"):
            q.collect(engine=engine)


@pytest.mark.parametrize("engine", ["streaming", "in-memory"])
def test_decimal_sum_skips_values_under_null_lists(
    engine: Literal["streaming", "in-memory"],
) -> None:
    # The masked first row would overflow.
    big = D(9 * 10**37)
    dtype = pl.List(pl.Decimal(38, 0))
    df = pl.DataFrame(
        {
            "a": [[big, big], [D(1), D(1)]],
            "b": [[[big, big]], [[D(1), D(1)]]],
            "mask": [False, True],
        },
        schema={"a": dtype, "b": pl.List(dtype), "mask": pl.Boolean},
    ).with_columns(c=pl.col("a").list.to_array(2))
    total = pl.element().sum()
    masked = df.select(pl.when("mask").then(pl.col("a", "b", "c")))
    q = masked.lazy().select(
        a=pl.col("a").list.agg(total),
        a_eval=pl.col("a").list.eval(total),
        b=pl.col("b").list.eval(pl.element().list.agg(total)),
        c=pl.col("c").arr.agg(total),
    )
    out = q.collect(engine=engine)
    assert out.rows() == [(None,) * 4, (D(2), [D(2)], [D(2)], D(2))]


@pytest.mark.parametrize("engine", ["streaming", "in-memory"])
@pytest.mark.parametrize("n", [1, 20])
def test_decimal_sum_skips_values_of_unselected_rows(
    engine: Literal["streaming", "in-memory"], n: int
) -> None:
    # The lists in the unselected rows would overflow.
    big = D(9 * 10**37)
    df = pl.DataFrame(
        {"a": [[big, big], [D(1), D(1)]] * n, "mask": [False, True] * n},
        schema={"a": pl.List(pl.Decimal(38, 0)), "mask": pl.Boolean},
    ).with_columns(b=pl.col("a").list.to_array(2))
    total = pl.element().sum()
    exprs = {
        "agg": pl.col("a").list.agg(total),
        "eval": pl.col("a").list.eval(total).list.first(),
        "arr": pl.col("b").arr.agg(total),
        "sum": pl.col("a").list.sum(),
    }
    mask = pl.col("mask")
    for q in (
        df.lazy().select(**{k: pl.when(mask).then(e) for k, e in exprs.items()}),
        df.lazy().select(
            **{k: pl.when(~mask).then(None).otherwise(e) for k, e in exprs.items()}
        ),
    ):
        assert q.collect(engine=engine).rows() == [(None,) * 4, (D(2),) * 4] * n

    grouped = (
        df.lazy()
        .group_by("mask", maintain_order=True)
        .agg(pl.when("mask").then(e).sum().alias(k) for k, e in exprs.items())
    )
    expected = [(False, *[D(0)] * 4), (True, *[D(2 * n)] * 4)]
    assert grouped.collect(engine=engine).rows() == expected


@pytest.mark.parametrize("engine", ["streaming", "in-memory"])
@pytest.mark.parametrize("is_sorted", [True, False])
def test_decimal_sum_does_not_depend_on_order(
    engine: Literal["streaming", "in-memory"], is_sorted: bool
) -> None:
    # The first values overflow an i128, the total fits.
    big = D(9 * 10**37)
    df = pl.DataFrame(
        {"g": [1] * 6, "d": [big, big, None, D(1), -big, -big]},
        schema={"g": pl.Int64, "d": pl.Decimal(38, 0)},
    )
    if is_sorted:
        df = df.set_sorted("g")
    chunks = pl.concat([df[:1], df[1:4], df[4:]], rechunk=False)
    total = pl.col("d").sum()
    for lf in (df.lazy(), chunks.lazy()):
        for q in (
            lf.select(total),
            lf.group_by("g").agg(total).select("d"),
            lf.select(total.over("g")).unique(),
            lf.group_by("g")
            .agg(pl.col("d").filter(pl.col("d") != 1).sum() + 1)
            .select("d"),
        ):
            assert q.collect(engine=engine).item() == 1


@pytest.mark.parametrize("engine", ["streaming", "in-memory"])
@pytest.mark.parametrize("scale", [0, 1, 7, 16, 30, 38])
def test_decimal_mean_is_nearest_float(
    engine: Literal["streaming", "in-memory"], scale: int
) -> None:
    rng = Random(0)
    groups = [
        [10**37 // 3] * 3,
        [9 * 10**37] * 3,
        [19_000_000_000_000_001 + i for i in (0, 1)],
    ]
    groups += [
        [rng.randrange(-(10**d), 10**d) for _ in range(rng.randint(1, 6))]
        for d in range(1, 39)
    ]
    rows = [
        (g, D((v < 0, D(abs(v)).as_tuple().digits, -scale)))
        for g, vs in enumerate(groups)
        for v in vs
    ]
    df = pl.DataFrame(
        rows, schema={"g": pl.Int64, "d": pl.Decimal(38, scale)}, orient="row"
    )
    expected = [float(Fraction(sum(vs), len(vs) * 10**scale)) for vs in groups]
    mean = pl.col("d").mean()
    for lf in (df.lazy(), df.set_sorted("g").lazy()):
        out = lf.group_by("g").agg(mean).sort("g").collect(engine=engine)
        assert out["d"].to_list() == expected
    for g, x in enumerate(expected):
        q = df.lazy().filter(pl.col("g") == g).select(mean)
        assert q.collect(engine=engine).item() == x


@pytest.mark.parametrize("engine", ["streaming", "in-memory"])
def test_decimal_rolling_sum_mean(engine: Literal["streaming", "in-memory"]) -> None:
    big = D(9 * 10**37)
    values = [big, big, None, -big, -big, None, None, D(1), D(2)]
    lf = pl.LazyFrame(
        {"i": range(9), "d": values}, schema={"i": pl.Int64, "d": pl.Decimal(38, 0)}
    )
    q = lf.rolling("i", period="4i").agg(mean=pl.col("d").mean())
    expected = [9e37, 9e37, 9e37, 3e37, -3e37, -9e37, -9e37, -4.5e37, 1.5]
    assert q.collect(engine=engine)["mean"].to_list() == pytest.approx(expected)
    q = lf.tail(4).rolling("i", period="3i").agg(sum=pl.col("d").sum())
    assert q.collect(engine=engine)["sum"].to_list() == [0, 0, 1, 3]


@pytest.mark.parametrize("engine", ["streaming", "in-memory"])
def test_decimal_mean_sum_ignore_values_under_nulls(
    engine: Literal["streaming", "in-memory"],
) -> None:
    # The null slots hold 1000, which must not be added.
    values = [1, 1000, 3, 1000, 5]
    validity = [True, False, True, False, True]
    data = pa.py_buffer(b"".join(v.to_bytes(16, "little", signed=True) for v in values))
    mask = pa.array(validity).buffers()[1]
    arr = pa.Array.from_buffers(pa.decimal128(38, 0), len(values), [mask, data])
    chunk = pl.Series("d", arr)
    dtype = pl.Decimal(38, 0)
    all_null = pl.Series("d", [None, None, None], dtype=dtype)
    last = pl.Series("d", [D(7)], dtype=dtype)
    # `chunk[1:]` starts in the middle of a validity byte.
    s = pl.concat([chunk, chunk[1:], all_null, last], rechunk=False)
    assert s.n_chunks() == 4

    q = s.to_frame().lazy().select(sum=pl.col("d").sum(), mean=pl.col("d").mean())
    expected = pl.DataFrame(
        {"sum": [D(24)], "mean": [4.0]}, schema={"sum": dtype, "mean": pl.Float64}
    )
    assert_frame_equal(q.collect(engine=engine), expected)


@pytest.mark.parametrize("engine", ["streaming", "in-memory"])
def test_decimal_mean_sum_past_i128_across_chunks(
    engine: Literal["streaming", "in-memory"],
) -> None:
    dtype = pl.Decimal(38, 0)
    big = pl.Series("d", [D(10**38 - 1)], dtype=dtype)
    s = pl.concat([big, big, big], rechunk=False).to_frame().lazy()
    out = s.select(pl.col("d").mean()).collect(engine=engine)
    assert out.item() == pytest.approx(1e38)
    with pytest.raises(ComputeError, match="overflow in decimal addition in sum"):
        s.select(pl.col("d").sum()).collect(engine=engine)


def _mixed_scale_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {"a": [D("99999.99")], "b": [D("0.333")]},
        schema={"a": pl.Decimal(7, 2), "b": pl.Decimal(3, 3)},
    )


def test_decimal_mixed_scale_ops_no_lossy_cast() -> None:
    # The common type Decimal(7, 3) can't hold 99999.99, this used to give nulls.
    df = _mixed_scale_frame()
    expected = pl.DataFrame(
        {
            "add": [D("100000.323")],
            "sub": [D("99999.657")],
            "mul": [D("33299.997")],
            "div": [D("300300.270")],
            "gt": [True],
            "eq": [False],
        },
        schema={
            "add": pl.Decimal(38, 3),
            "sub": pl.Decimal(38, 3),
            "mul": pl.Decimal(38, 3),
            "div": pl.Decimal(38, 3),
            "gt": pl.Boolean,
            "eq": pl.Boolean,
        },
    )
    a, b = pl.col("a"), pl.col("b")
    exprs = {
        "add": a + b,
        "sub": a - b,
        "mul": a * b,
        "div": a / b,
        "gt": a > b,
        "eq": a == b,
    }
    assert_frame_equal(df.select(**exprs), expected)

    q = df.lazy().select(**exprs)
    assert q.collect_schema() == expected.schema
    assert_frame_equal(q.collect(), expected)

    sql = df.sql(
        "SELECT a + b AS add, a - b AS sub, a * b AS mul, a / b AS div, "
        "a > b AS gt, a = b AS eq FROM self"
    )
    # SQL `*` keeps the scale sum, `/` has at least 16 decimals.
    sql_expected = expected.with_columns(
        mul=pl.lit(D("33299.99667"), pl.Decimal(38, 5)),
        div=pl.lit(D("300300.2702702702702703"), pl.Decimal(38, 16)),
    )
    assert_frame_equal(sql, sql_expected)

    sa, sb = df["a"], df["b"]
    assert_series_equal(sa + sb, expected["add"].alias("a"))
    assert_series_equal(sa - sb, expected["sub"].alias("a"))
    assert_series_equal(sa * sb, expected["mul"].alias("a"))
    assert_series_equal(sa / sb, expected["div"].alias("a"))
    assert_series_equal(sa > sb, expected["gt"].alias("a"))
    assert_series_equal(sa == sb, expected["eq"].alias("a"))


def test_decimal_mul_rounds_half_even() -> None:
    df = pl.DataFrame(
        {"a": [D("0.25"), D("0.35"), D("-0.25"), D("-0.35")], "b": [D("0.5")] * 4},
        schema={"a": pl.Decimal(3, 2), "b": pl.Decimal(2, 1)},
    )
    out = df.select(pl.col("a") * pl.col("b"))
    expected = pl.Series(
        "a", [D("0.12"), D("0.18"), D("-0.12"), D("-0.18")], dtype=pl.Decimal(38, 2)
    )
    assert_series_equal(out.to_series(), expected)


def test_decimal_mixed_scale_beyond_common_precision() -> None:
    # Comparing needs 39 digits at the common scale 3.
    df = pl.DataFrame(
        {"a": [D(10**35)], "b": [D("0.001")]},
        schema={"a": pl.Decimal(38, 2), "b": pl.Decimal(3, 3)},
    )
    a, b = pl.col("a"), pl.col("b")
    out = df.select(gt=a > b, lt=a < b, eq=a == b, mul=a * b, rdiv=b / a, sub=a - b)
    assert out.to_dicts() == [
        {
            "gt": True,
            "lt": False,
            "eq": False,
            "mul": D(10**32),
            "rdiv": D("0.000"),
            "sub": D("9" * 35 + ".999"),
        }
    ]
    assert out.schema["rdiv"] == pl.Decimal(38, 3)
    assert (df["a"] > df["b"]).to_list() == [True]

    for expr in [a / b, a + b]:
        with pytest.raises(ComputeError, match="overflow in decimal"):
            df.select(expr)
    with pytest.raises(ComputeError, match="overflow in decimal"):
        df["a"] / df["b"]


def test_decimal_supertype_keeps_integer_digits() -> None:
    df = _mixed_scale_frame()
    out = df.select(
        c=pl.coalesce(pl.col("a"), pl.col("b")),
        w=pl.when(pl.lit(False)).then(pl.col("b")).otherwise(pl.col("a")),
    )
    assert out.schema == pl.Schema({"c": pl.Decimal(8, 3), "w": pl.Decimal(8, 3)})
    assert out.row(0) == (D("99999.990"), D("99999.990"))

    out = pl.concat([df.select("a"), df.select(a="b")], how="vertical_relaxed")
    assert out.schema == pl.Schema({"a": pl.Decimal(8, 3)})
    assert out["a"].to_list() == [D("99999.990"), D("0.333")]


def test_decimal_supertype_overflow_raises() -> None:
    # The supertype Decimal(38, 3) can't hold 10^35, which must raise, not be null.
    df = pl.DataFrame(
        {"a": [D(10**35)], "b": [D("0.001")]},
        schema={"a": pl.Decimal(38, 2), "b": pl.Decimal(3, 3)},
    )
    for expr in [
        pl.coalesce(pl.col("a"), pl.col("b")),
        pl.coalesce(pl.col("b"), pl.col("a")),
        pl.when(pl.lit(False)).then(pl.col("b")).otherwise(pl.col("a")),
    ]:
        with pytest.raises(InvalidOperationError, match="conversion"):
            df.select(expr)

    with pytest.raises(InvalidOperationError, match="conversion"):
        pl.concat([df.select("b"), df.select(b="a")], how="vertical_relaxed")
    with pytest.raises(InvalidOperationError, match="conversion"):
        df.select(pl.coalesce(pl.col("b"), pl.lit(D(10**35), pl.Decimal(38, 2))))


def test_decimal_add_sub_cancellation() -> None:
    df = pl.DataFrame(
        {
            # Aligning 10^37 to scale 1 exceeds 38 digits.
            "a": [D(10**37)],
            "b": [D("9999999999999999999999999999999999999.9")],
            # Aligning 1.8 * 10^18 to scale 20 overflows i128.
            "c": [D(18 * 10**17)],
            "d": [D(-9 * 10**17)],
        },
        schema={
            "a": pl.Decimal(38, 0),
            "b": pl.Decimal(38, 1),
            "c": pl.Decimal(38, 0),
            "d": pl.Decimal(38, 20),
        },
    )
    out = df.select(ab=pl.col("a") - pl.col("b"), cd=pl.col("c") + pl.col("d"))
    assert out.row(0) == (D("0.1"), D(9 * 10**17))
    assert out.schema == pl.Schema({"ab": pl.Decimal(38, 1), "cd": pl.Decimal(38, 20)})
    assert (df["a"] - df["b"]).to_list() == [D("0.1")]

    with pytest.raises(ComputeError, match="overflow in decimal"):
        df.select(pl.col("a") + pl.col("b"))


def test_decimal_add_sub_scalar_mixed_scale() -> None:
    df = pl.DataFrame(
        {"a": [D("0.05"), None, D("1.25")]}, schema={"a": pl.Decimal(15, 2)}
    )
    a = pl.col("a")
    out = df.select(
        rsub=1 - a,
        add=a + pl.lit(D("0.5"), pl.Decimal(2, 1)),
        # 10^36 doesn't fit Decimal(38, 2) on its own, only the differences do.
        big=a - pl.lit(D(10**36), pl.Decimal(38, 0)),
        null=pl.lit(None, pl.Decimal(2, 1)) + a,
    )
    assert out.to_dict(as_series=False) == {
        "rsub": [D("0.95"), None, D("-0.25")],
        "add": [D("0.55"), None, D("1.75")],
        "big": [D("-" + "9" * 36 + ".95"), None, D("-" + "9" * 35 + "8.75")],
        "null": [None, None, None],
    }
    assert out.schema == pl.Schema(dict.fromkeys(out.columns, pl.Decimal(38, 2)))

    with pytest.raises(ComputeError, match="overflow in decimal"):
        df.select(pl.lit(D(-(10**36)), pl.Decimal(38, 0)) - a)


def test_decimal_add_sub_mul_overflow_in_null_slot() -> None:
    df = pl.DataFrame(
        {"a": [D(9 * 10**37), D(1)], "valid": [False, True]},
        schema={"a": pl.Decimal(38, 0), "valid": pl.Boolean},
    )
    # The null slot keeps 9 * 10^37.
    b = pl.when("valid").then("a")
    c = pl.lit(D(-5 * 10**37), pl.Decimal(38, 0))
    out = df.select(add=b + b, sub=b - c, mul=b * b)
    assert out.to_dict(as_series=False) == {
        "add": [None, D(2)],
        "sub": [None, D(5 * 10**37 + 1)],
        "mul": [None, D(1)],
    }

    a = pl.col("a")
    for expr in [a + a, a - c, a * a]:
        with pytest.raises(ComputeError, match="overflow in decimal"):
            df.select(expr)


@pytest.mark.parametrize("shift", [0, 1])
def test_decimal_add_sub_mul_i64_edges(shift: int) -> None:
    lo, hi = -(2**63), 2**63 - 1
    # With shift 1, the second chunk has values that don't fit an i64.
    a = [lo, hi, 7, lo - shift, hi + shift, None]
    b = [hi, lo, None, lo, hi + shift, 7]
    df = pl.concat(
        [
            pl.DataFrame(
                {"a": a[i : i + 3], "b": b[i : i + 3]},
                schema=[("a", pl.Int128), ("b", pl.Int128)],
            )
            for i in (0, 3)
        ],
        rechunk=False,
    ).cast(pl.Decimal(38, 0))
    out = df.select(
        add=pl.col.a + pl.col.b,
        sub=pl.col.a - pl.col.b,
        mul=pl.col.a * pl.col.b,
        sub_lit=1 - pl.col.a,
        mul_lit=pl.col.a * 3,
    )

    def expected(op: Callable[[int, int], int]) -> list[int | None]:
        return [
            None if x is None or y is None else op(x, y)
            for x, y in zip(a, b, strict=True)
        ]

    assert out.to_dict(as_series=False) == {
        "add": expected(operator.add),
        "sub": expected(operator.sub),
        "mul": expected(operator.mul),
        "sub_lit": [None if x is None else 1 - x for x in a],
        "mul_lit": [None if x is None else x * 3 for x in a],
    }


@pytest.mark.parametrize("last", [7, 2**63])
def test_decimal_add_mul_i64_blocks(last: int) -> None:
    # Spans several blocks of the i64 path, with the last value not fitting an i64.
    values = [*range(3000), last]
    s = pl.Series(values, dtype=pl.Int128).cast(pl.Decimal(38, 0))
    assert (s + s).to_list() == [2 * v for v in values]
    assert (s * s).to_list() == [v * v for v in values]


def test_decimal_integer_ops_mixed_scale() -> None:
    df = pl.DataFrame(
        {"a": [D("1.50"), None], "i": [1, 2]},
        schema={"a": pl.Decimal(3, 2), "i": pl.Int64},
    )
    out = df.select(
        gt=pl.col("a") > pl.col("i"),
        eq=pl.col("a") == 1.5,
        add=pl.col("a") + pl.col("i"),
        big=pl.col("a") * 10**18,
    )
    assert out.to_dict(as_series=False) == {
        "gt": [True, None],
        "eq": [True, None],
        "add": [D("2.50"), None],
        "big": [D("1500000000000000000.00"), None],
    }
    assert out.schema["add"] == pl.Decimal(38, 2)

    big = pl.Series([10**38], dtype=pl.Int128)
    with pytest.raises(InvalidOperationError, match="conversion"):
        df["a"][:1] + big


def test_decimal_div_by_zero_mixed_scale() -> None:
    df = pl.DataFrame(
        {"a": [D("1.5")], "b": [D("0.000")]},
        schema={"a": pl.Decimal(2, 1), "b": pl.Decimal(4, 3)},
    )
    with pytest.raises(ComputeError, match="division by zero"):
        df.select(pl.col("a") / pl.col("b"))
    assert df.select(pl.lit(None, pl.Decimal(2, 1)) / pl.col("b")).item() is None


def test_decimal_rem_floor_div_exact() -> None:
    # `%` and `//` are exact and floored like the float and integer operators: the
    # remainder takes the divisor's sign.
    df = pl.DataFrame(
        {
            "a": [D("-7.50"), D("7.50"), D("3.01"), None],
            "b": [D("2.0"), D("-2.0"), D("1.0"), D("1.0")],
            "i": [2, 2, 3, 1],
        },
        schema={"a": pl.Decimal(7, 2), "b": pl.Decimal(3, 1), "i": pl.Int64},
    )
    res = df.select(
        rem=pl.col("a") % pl.col("b"),
        floor_div=pl.col("a") // pl.col("b"),
        rem_int=pl.col("a") % pl.col("i"),
        int_rem=pl.col("i") % pl.col("a"),
    )
    assert res.schema == pl.Schema(
        dict.fromkeys(["rem", "floor_div", "rem_int", "int_rem"], pl.Decimal(38, 2))
    )
    assert res.to_dict(as_series=False) == {
        "rem": [D("0.50"), D("-0.50"), D("0.01"), None],
        "floor_div": [D("-4.00"), D("-4.00"), D("3.00"), None],
        "rem_int": [D("0.50"), D("1.50"), D("0.01"), None],
        "int_rem": [D("-5.50"), D("2.00"), D("3.00"), None],
    }
    # the float operators agree where the values are exact in binary
    floats = df.select(pl.col("a", "b").cast(pl.Float64)).select(
        rem=pl.col("a") % pl.col("b"), floor_div=pl.col("a") // pl.col("b")
    )
    assert floats["rem"].to_list()[:2] == [0.5, -0.5]
    assert floats["floor_div"].to_list()[:2] == [-4.0, -4.0]

    sa, sb = df["a"], df["b"]
    assert (sa % sb).to_list() == res["rem"].to_list()
    assert (sa // sb).to_list() == res["floor_div"].to_list()


def test_decimal_rem_mixed_scale_beyond_common_precision() -> None:
    # aligning 10^37 to scale 1 needs 39 digits, but 10^37 % 0.3 = 0.1 fits
    df = pl.DataFrame(
        {"a": [D(10**37)], "b": [D("0.3")]},
        schema={"a": pl.Decimal(38, 0), "b": pl.Decimal(1, 1)},
    )
    assert df.select(pl.col("a") % pl.col("b")).item() == D("0.1")
    with pytest.raises(pl.exceptions.ComputeError, match="division by zero"):
        df.select(pl.col("a") % pl.lit(D("0"), pl.Decimal(1, 0)))


def test_decimal_rounding_widens_precision() -> None:
    # rounding away from zero can carry into another integer digit: 9.5 -> 10.0
    s = pl.Series([D("9.5"), D("-9.5"), D("0.5")], dtype=pl.Decimal(2, 1))
    for out in (s.ceil(), s.floor(), s.round(0), s.round_sig_figs(1)):
        assert out.dtype == pl.Decimal(3, 1)
    assert s.ceil().to_list() == [D("10.0"), D("-9.0"), D("1.0")]
    assert s.floor().to_list() == [D("9.0"), D("-10.0"), D("0.0")]
    assert s.round(0).to_list() == [D("10.0"), D("-10.0"), D("0.0")]
    assert s.round(0, mode="half_away_from_zero").to_list() == [
        D("10.0"),
        D("-10.0"),
        D("1.0"),
    ]
    assert s.round_sig_figs(1).to_list() == [D("10.0"), D("-10.0"), D("0.5")]
    # nothing to round: the dtype is unchanged
    assert s.round(1).dtype == pl.Decimal(2, 1)
    assert s.truncate(0).dtype == pl.Decimal(2, 1)

    lf = pl.LazyFrame({"a": s})
    q = lf.select(pl.col("a").ceil(), r=pl.col("a").round(0), r1=pl.col("a").round(1))
    assert q.collect_schema() == q.collect().schema

    # at precision 38 there is no digit left for the carry
    m = pl.Series([D("9" * 37 + ".5")], dtype=pl.Decimal(38, 1))
    with pytest.raises(pl.exceptions.ComputeError, match="overflow in decimal ceil"):
        m.ceil()
    # half-to-even at scale 38 doesn't overflow while comparing to the half
    t = pl.Series([D("0." + "5" + "0" * 37)], dtype=pl.Decimal(38, 38))
    assert t.round(0).to_list() == [D("0")]


def test_decimal_sign_and_sums_widen_precision() -> None:
    # 1 and 1.8 need an integer digit that Decimal(1, 1) doesn't have
    s = pl.Series([D("0.9"), D("-0.5"), D("0.0"), None], dtype=pl.Decimal(1, 1))
    lf = pl.LazyFrame({"a": s, "g": [1, 1, 2, 2]})
    q = lf.select(
        sign=pl.col("a").sign(),
        cum_sum=pl.col("a").cum_sum().over("g"),
        list_sum=pl.concat_list("a", "a").list.sum(),
    )
    out = q.collect()
    assert q.collect_schema() == out.schema
    assert out.schema == {
        "sign": pl.Decimal(2, 1),
        "cum_sum": pl.Decimal(38, 1),
        "list_sum": pl.Decimal(38, 1),
    }
    assert out.to_dict(as_series=False) == {
        "sign": [D("1.0"), D("-1.0"), D("0.0"), None],
        "cum_sum": [D("0.9"), D("0.4"), D("0.0"), None],
        "list_sum": [D("1.8"), D("-1.0"), D("0.0"), D("0.0")],
    }
    agg = lf.group_by("g", maintain_order=True).agg(pl.col("a").cum_sum())
    assert agg.collect_schema() == agg.collect().schema
    assert agg.collect()["a"].to_list() == [[D("0.9"), D("0.4")], [D("0.0"), None]]

    # at scale 38 the sign of a nonzero value isn't representable
    tiny = pl.Series([D("0." + "0" * 37 + "1")], dtype=pl.Decimal(38, 38))
    with pytest.raises(pl.exceptions.ComputeError, match="sign of a nonzero"):
        tiny.sign()
    assert (tiny * 0).sign().to_list() == [D("0")]


def test_decimal_to_float_is_correctly_rounded() -> None:
    # rounding the mantissa to a float before dividing by 10^16 is one ULP off
    x = D("0.9728340843400927")
    s = pl.Series([x, -x], dtype=pl.Decimal(16, 16))
    assert s.cast(pl.Float64).to_list() == [0.9728340843400927, -0.9728340843400927]
    assert pl.select(pl.lit(x).cast(pl.Float64)).item() == 0.9728340843400927
    big = pl.Series([D("1" * 30 + "." + "3" * 8)], dtype=pl.Decimal(38, 8))
    assert big.cast(pl.Float64).item() == float("1" * 30 + "." + "3" * 8)


def test_float_to_decimal_is_correctly_rounded_30074() -> None:
    # The magnitudes are a bit above the midpoint, but |x| * 10^4 rounds to it.
    xs = [71.47265, 203.99725, 203.84985, -71.47265]
    # 300.65625 is exactly a midpoint and rounds to even.
    xs += [300.65625]
    s = pl.Series(xs)
    expected = [D(x).quantize(D("0.0001"), rounding=ROUND_HALF_EVEN) for x in xs]
    assert expected == [
        D("71.4727"),
        D("203.9973"),
        D("203.8499"),
        D("-71.4727"),
        D("300.6562"),
    ]
    assert s.cast(pl.Decimal(18, 4)).to_list() == expected
    assert pl.select(pl.lit(71.47265).cast(pl.Decimal(18, 4))).item() == D("71.4727")
    ctx = pl.SQLContext(df=s.to_frame("x"))
    sql = ctx.execute("SELECT CAST(x AS DECIMAL(18, 4)) AS x FROM df", eager=True)
    # SQL rounds a midpoint away from zero.
    assert sql["x"].to_list() == [*expected[:-1], D("300.6563")]

    # The double 2.675 is a bit below 2.675.
    assert pl.Series([2.675]).cast(pl.Decimal(10, 2)).item() == D("2.67")

    # the scaled value must fit the precision
    assert pl.Series([99999.5, 99999.4]).cast(
        pl.Decimal(5, 0), strict=False
    ).to_list() == [None, D("99999")]
    assert pl.Series([1e30, 1e-30]).cast(
        pl.Decimal(38, 38), strict=False
    ).to_list() == [None, D("1e-30")]
    with pytest.raises(InvalidOperationError):
        pl.Series([1e17]).cast(pl.Decimal(18, 4))


def test_decimal_is_in_exact() -> None:
    # decimals of any scale and integers are compared exactly, without rounding
    a = pl.Series([D("1.00"), D("0.05")], dtype=pl.Decimal(7, 2))
    other = pl.Series([D("1.0"), D("0.051")], dtype=pl.Decimal(4, 3))
    assert a.is_in(other.implode()).to_list() == [True, False]

    ints = pl.Series([1, 2], dtype=pl.Int32)
    decimals = pl.Series([D("1.5"), D("2")], dtype=pl.Decimal(3, 1))
    assert ints.is_in(decimals.implode()).to_list() == [False, True]
    assert decimals.is_in(ints.implode()).to_list() == [False, True]

    # float data still can't be compared with a decimal
    with pytest.raises(pl.exceptions.InvalidOperationError, match="cannot check"):
        pl.Series([1.0]).is_in(pl.Series([D("1.0")]).implode())
