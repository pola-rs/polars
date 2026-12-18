from __future__ import annotations

from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING

import pytest

import polars as pl
from polars.exceptions import InvalidOperationError, ShapeError
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from polars._typing import TimeUnit


def test_empty_duration() -> None:
    s = pl.DataFrame([], {"days": pl.Int32}).select(pl.duration(days="days"))
    assert s.dtypes == [pl.Duration("us")]
    assert s.shape == (0, 1)

    # (an empty input only broadcasts against scalars)
    df = pl.DataFrame({"a": [1, 2, 3]})
    empty = pl.col("a").filter(pl.col("a") > 100)
    assert df.select(pl.duration(days=1, hours=empty)).shape == (0, 1)
    with pytest.raises(ShapeError):
        df.select(pl.duration(days="a", hours=empty))


@pytest.mark.parametrize(
    ("time_unit", "expected"),
    [
        ("ms", timedelta(days=1, minutes=2, seconds=3, milliseconds=4)),
        ("us", timedelta(days=1, minutes=2, seconds=3, milliseconds=4, microseconds=5)),
        ("ns", timedelta(days=1, minutes=2, seconds=3, milliseconds=4, microseconds=5)),
    ],
)
def test_duration_time_units(time_unit: TimeUnit, expected: timedelta) -> None:
    result = pl.LazyFrame().select(
        duration=pl.duration(
            days=1,
            minutes=2,
            seconds=3,
            milliseconds=4,
            microseconds=5,
            nanoseconds=6,
            time_unit=time_unit,
        )
    )
    assert result.collect_schema()["duration"] == pl.Duration(time_unit)
    assert result.collect()["duration"].item() == expected
    if time_unit == "ns":
        assert (
            result.collect()["duration"].dt.total_nanoseconds().item() == 86523004005006
        )


def test_datetime_duration_offset() -> None:
    df = pl.DataFrame(
        {
            "datetime": [
                datetime(1999, 1, 1, 7),
                datetime(2022, 1, 2, 14),
                datetime(3000, 12, 31, 21),
            ],
            "add": [1, 2, -1],
        }
    )
    out = df.select(
        (pl.col("datetime") + pl.duration(weeks="add")).alias("add_weeks"),
        (pl.col("datetime") + pl.duration(days="add")).alias("add_days"),
        (pl.col("datetime") + pl.duration(hours="add")).alias("add_hours"),
        (pl.col("datetime") + pl.duration(seconds="add")).alias("add_seconds"),
        (pl.col("datetime") + pl.duration(microseconds=pl.col("add") * 1000)).alias(
            "add_usecs"
        ),
    )
    expected = pl.DataFrame(
        {
            "add_weeks": [
                datetime(1999, 1, 8, 7),
                datetime(2022, 1, 16, 14),
                datetime(3000, 12, 24, 21),
            ],
            "add_days": [
                datetime(1999, 1, 2, 7),
                datetime(2022, 1, 4, 14),
                datetime(3000, 12, 30, 21),
            ],
            "add_hours": [
                datetime(1999, 1, 1, hour=8),
                datetime(2022, 1, 2, hour=16),
                datetime(3000, 12, 31, hour=20),
            ],
            "add_seconds": [
                datetime(1999, 1, 1, 7, second=1),
                datetime(2022, 1, 2, 14, second=2),
                datetime(3000, 12, 31, 20, 59, 59),
            ],
            "add_usecs": [
                datetime(1999, 1, 1, 7, microsecond=1000),
                datetime(2022, 1, 2, 14, microsecond=2000),
                datetime(3000, 12, 31, 20, 59, 59, 999000),
            ],
        }
    )
    assert_frame_equal(out, expected)


def test_date_duration_offset() -> None:
    df = pl.DataFrame(
        {
            "date": [date(10, 1, 1), date(2000, 7, 5), date(9990, 12, 31)],
            "offset": [365, 7, -31],
        }
    )
    out = df.select(
        (pl.col("date") + pl.duration(days="offset")).alias("add_days"),
        (pl.col("date") - pl.duration(days="offset")).alias("sub_days"),
        (pl.col("date") + pl.duration(weeks="offset")).alias("add_weeks"),
        (pl.col("date") - pl.duration(weeks="offset")).alias("sub_weeks"),
    )
    assert out.to_dict(as_series=False) == {
        "add_days": [date(11, 1, 1), date(2000, 7, 12), date(9990, 11, 30)],
        "sub_days": [date(9, 1, 1), date(2000, 6, 28), date(9991, 1, 31)],
        "add_weeks": [date(16, 12, 30), date(2000, 8, 23), date(9990, 5, 28)],
        "sub_weeks": [date(3, 1, 3), date(2000, 5, 17), date(9991, 8, 5)],
    }


def test_add_duration_3786() -> None:
    df = pl.DataFrame(
        {
            "datetime": [datetime(2022, 1, 1), datetime(2022, 1, 2)],
            "add": [1, 2],
        }
    )
    assert df.slice(0, 1).with_columns(
        (pl.col("datetime") + pl.duration(weeks="add")).alias("add_weeks"),
        (pl.col("datetime") + pl.duration(days="add")).alias("add_days"),
        (pl.col("datetime") + pl.duration(seconds="add")).alias("add_seconds"),
        (pl.col("datetime") + pl.duration(milliseconds="add")).alias(
            "add_milliseconds"
        ),
        (pl.col("datetime") + pl.duration(hours="add")).alias("add_hours"),
    ).to_dict(as_series=False) == {
        "datetime": [datetime(2022, 1, 1, 0, 0)],
        "add": [1],
        "add_weeks": [datetime(2022, 1, 8, 0, 0)],
        "add_days": [datetime(2022, 1, 2, 0, 0)],
        "add_seconds": [datetime(2022, 1, 1, 0, 0, 1)],
        "add_milliseconds": [datetime(2022, 1, 1, 0, 0, 0, 1000)],
        "add_hours": [datetime(2022, 1, 1, 1, 0)],
    }


@pytest.mark.parametrize(
    ("time_unit", "ms", "us", "ns"),
    [
        ("ms", 11, 0, 0),
        ("us", 0, 11_007, 0),
        ("ns", 0, 0, 11_007_003),
    ],
)
def test_duration_subseconds_us(time_unit: TimeUnit, ms: int, us: int, ns: int) -> None:
    result = pl.duration(
        milliseconds=6, microseconds=4_005, nanoseconds=1_002_003, time_unit=time_unit
    )
    expected = pl.duration(
        milliseconds=ms, microseconds=us, nanoseconds=ns, time_unit=time_unit
    )
    assert_frame_equal(pl.select(result), pl.select(expected))


def test_duration_time_unit_ns() -> None:
    result = pl.duration(milliseconds=4, microseconds=3_000, nanoseconds=10)
    expected = pl.duration(
        milliseconds=4, microseconds=3_000, nanoseconds=10, time_unit="ns"
    )
    assert_frame_equal(pl.select(result), pl.select(expected))


def test_duration_time_unit_us() -> None:
    result = pl.duration(milliseconds=4, microseconds=3_000)
    expected = pl.duration(milliseconds=4, microseconds=3_000, time_unit="us")
    assert_frame_equal(pl.select(result), pl.select(expected))


def test_duration_time_unit_ms() -> None:
    result = pl.duration(milliseconds=4)
    expected = pl.duration(milliseconds=4, time_unit="us")
    assert_frame_equal(pl.select(result), pl.select(expected))


def test_duration_wildcard_expansion() -> None:
    # Test that wildcard expansions occurs correctly in pl.duration
    # https://github.com/pola-rs/polars/issues/19007
    df = df = pl.DataFrame({"a": [1], "b": [2]})
    assert df.select(pl.duration(hours=pl.all()).name.keep()).to_dict(
        as_series=False
    ) == {"a": [timedelta(seconds=3600)], "b": [timedelta(seconds=7200)]}


@pytest.mark.parametrize(
    "field",
    [
        "weeks",
        "days",
        "hours",
        "minutes",
        "seconds",
        "milliseconds",
        "microseconds",
        "nanoseconds",
    ],
)
@pytest.mark.parametrize("time_unit", ["ms", "us", "ns"])
def test_duration_untyped_null(field: str, time_unit: TimeUnit) -> None:
    # an untyped null in any field gives a null duration, whether that field is
    # coarser than, equal to, or finer than the time unit
    lf = pl.LazyFrame(
        {"x": [None, None], "i": [1, 2], "f": [1.5, 2.5]},
        schema={"x": pl.Null, "i": pl.Int32, "f": pl.Float64},
    )
    other_field = "days" if field == "hours" else "hours"
    dtype = pl.Duration(time_unit)

    for null in (pl.lit(None), pl.col("x")):
        for other in (pl.col("i"), pl.col("f")):
            result = lf.select(
                d=pl.duration(
                    **{field: null, other_field: other},
                    time_unit=time_unit,
                )
            )
            assert result.collect_schema() == {"d": dtype}
            assert_frame_equal(
                result.collect(),
                pl.DataFrame({"d": [None, None]}, schema={"d": dtype}),
            )

    # all inputs literal; the null must not be read as zero
    for other in (pl.lit(None), pl.lit(1)):
        result = pl.LazyFrame().select(
            d=pl.duration(
                **{field: pl.lit(None), other_field: other},
                time_unit=time_unit,
            )
        )
        assert_frame_equal(
            result.collect(),
            pl.DataFrame({"d": [None]}, schema={"d": dtype}),
        )


def test_duration_from_i128_23050() -> None:
    assert_frame_equal(
        pl.DataFrame(
            [
                pl.Series("a", [1478262, 84879], pl.Int128),
                pl.Series("b", [532440, 309209], pl.Int128),
            ]
        ).select(
            pl.duration(microseconds=pl.col.a + pl.col.b).alias("c"),
        ),
        pl.select(
            c=pl.duration(
                seconds=pl.lit(pl.Series([2, 0])),
                microseconds=pl.lit(pl.Series([10702, 394088])),
            )
        ),
    )


@pytest.mark.parametrize(
    ("components", "unit", "expected"),
    [
        # Sum integers before truncating towards zero in the output unit.
        ({"microseconds": 1, "nanoseconds": 999_999}, "ms", 1),
        ({"milliseconds": 2, "nanoseconds": -2_000_999}, "us", 0),
        ({"weeks": 50_000, "days": -349_999}, "ns", 86_400 * 10**9),
        ({"weeks": -50_000, "days": 349_999}, "ns", -86_400 * 10**9),
        ({"days": 300 * 365, "nanoseconds": 1}, "us", 300 * 365 * 86_400 * 10**6),
        ({"weeks": 15_000, "days": 2_000}, "ns", None),
        # Sum floats before truncating. Multiplying by a reciprocal can round up.
        ({"seconds": 1.0, "microseconds": -1.0}, "ms", 999),
        ({"nanoseconds": 4_413_651_200_609_999.5}, "us", 4_413_651_200_609),
        ({"nanoseconds": 71, "microseconds": 0.9289999999999999}, "us", 0),
        # Add the float subtotal to the exact integer subtotal, then truncate once.
        ({"nanoseconds": 999, "microseconds": 0.9995}, "us", 1),
        ({"nanoseconds": 500, "microseconds": -1.2}, "us", 0),
        ({"seconds": 1, "nanoseconds": -1, "milliseconds": 0.5}, "ms", 1_000),
        ({"nanoseconds": 2**53 + 1, "seconds": 0.0}, "ns", 2**53 + 1),
        (
            {"nanoseconds": 2**53 + 1, "seconds": 0.5, "milliseconds": -500.0},
            "ns",
            2**53 + 1,
        ),
        (
            {"seconds": 10**10, "nanoseconds": 1_000, "microseconds": 0.0},
            "us",
            10**16 + 1,
        ),
        ({"days": 200_000, "hours": -4_800_000.0}, "ns", 0),
        ({"nanoseconds": -(9 * 10**18), "seconds": 1.8e10}, "ns", 9 * 10**18),
        # Add the float subtotal's integer part exactly, rounding only the fractions.
        ({"nanoseconds": 2**53 + 1, "microseconds": 0.5}, "ns", 2**53 + 501),
        ({"nanoseconds": 2**60 + 1, "seconds": 1e-9}, "ns", 2**60 + 2),
        ({"nanoseconds": 2**60, "microseconds": -0.0005}, "ns", 2**60 - 1),
        ({"nanoseconds": -(2**60), "microseconds": 0.0005}, "ns", -(2**60) + 1),
        (
            {"nanoseconds": 9_100_000_000_000_001_999, "microseconds": 1.5},
            "us",
            9_100_000_000_000_003,
        ),
        (
            {"nanoseconds": 1_700_000_000_123_456_789, "seconds": 0.5},
            "ns",
            1_700_000_000_623_456_789,
        ),
        (
            {"days": 200_000, "nanoseconds": 1, "hours": -4_800_000.5},
            "us",
            -1_799_999_999,
        ),
        # Near the Int64 limits.
        ({"nanoseconds": -(2**63), "microseconds": -0.0005}, "ns", -(2**63)),
        ({"nanoseconds": 2**63 - 2, "microseconds": 0.0015}, "ns", 2**63 - 1),
        ({"nanoseconds": 2**63 - 2, "microseconds": 0.0025}, "ns", None),
        ({"days": 1, "seconds": float("nan")}, "ns", None),
        ({"milliseconds": float("inf")}, "ms", None),
        ({"milliseconds": float(2**63)}, "ms", None),
        ({"milliseconds": float(2**63 - 1024)}, "ms", 2**63 - 1024),
        ({"milliseconds": float(-(2**63))}, "ms", -(2**63)),
    ],
)
def test_duration_combines_components(
    components: dict[str, float], unit: TimeUnit, expected: int | None
) -> None:
    folded = pl.duration(**components, time_unit=unit)  # type: ignore[arg-type]
    assert folded.meta.is_literal(allow_aliasing=True)
    assert pl.select(folded.to_physical())["duration"].item() == expected

    df = pl.DataFrame({k: [v, None] for k, v in components.items()})
    columns = {k: pl.col(k) for k in components}
    physical = pl.duration(**columns, time_unit=unit).to_physical()  # type: ignore[arg-type]
    assert df.select(physical).to_series().to_list() == [expected, None]
    assert df.head(1).select(physical).item() == expected


def test_duration_broadcast_scalars() -> None:
    df = pl.DataFrame(
        {"h": [-4_800_000.0, -4_799_999.0, None], "i": [2, -25, 2**61]}
    ).with_columns(ns=pl.lit(1501), missing=pl.lit(None, dtype=pl.Int64))
    result = df.select(
        wide=pl.duration(days=200_000, hours="h", time_unit="ns"),
        int_col=pl.duration(days=1, hours="i"),
        scalar=pl.duration(nanoseconds="ns"),
        mixed=pl.duration(nanoseconds="ns", seconds=pl.col("h").first()),
        null_int=pl.duration(nanoseconds="missing", hours="h"),
        null_float=pl.duration(
            nanoseconds="ns", seconds=pl.lit(None, dtype=pl.Float64)
        ),
    ).select(pl.all().to_physical())
    assert result.to_dict(as_series=False) == {
        "wide": [0, 3_600 * 10**9, None],
        "int_col": [93_600 * 10**6, -3_600 * 10**6, None],
        "scalar": [1501] * 3,
        "mixed": [1501 - 4_800_000 * 10**9] * 3,
        "null_int": [None] * 3,
        "null_float": [None] * 3,
    }


def test_duration_misaligned_chunks_with_overflow() -> None:
    days = pl.Series("days", [200_000, 200_000]).append(pl.Series([None, 3, 4]))
    hours = pl.Series("hours", [-4_800_000, 0, 1]).append(pl.Series([4, 5]))
    df = pl.DataFrame([days, hours]).with_columns(
        s=pl.Series([0.25, 0.5, 1.0, 2.5, None])
    )
    result = (
        df.lazy()
        .select_seq(
            ns=pl.duration(days="days", hours="hours", seconds="s", time_unit="ns"),
            us=pl.duration(days="days", nanoseconds=1, seconds="s", time_unit="us"),
            masked=pl.duration(
                days=pl.when(pl.col("days") < 10).then("days"), hours=1, time_unit="ns"
            ),
        )
        .collect(engine="in-memory")
    )
    assert result["ns"].n_chunks() > 1
    assert result.rows() == [
        (timedelta(seconds=0.25), timedelta(days=200_000, seconds=0.25), None),
        (None, timedelta(days=200_000, seconds=0.5), None),
        (None, None, None),
        (
            timedelta(days=3, hours=4, seconds=2.5),
            timedelta(days=3, seconds=2.5),
            timedelta(days=3, hours=1),
        ),
        (None, None, timedelta(days=4, hours=1)),
    ]


@pytest.mark.parametrize(
    ("value", "error"),
    [
        (pl.lit(True), "expected integer or float dtype"),
        (pl.lit("1"), "expected integer or float dtype"),
        (pl.lit(Decimal("1.5")), "expected integer or float dtype"),
        (pl.lit(date(2020, 1, 1)), "expected integer or float dtype"),
        (pl.lit(2**63, dtype=pl.UInt64), "conversion from `u64` to `i64`"),
    ],
)
def test_duration_invalid_input(value: pl.Expr, error: str) -> None:
    for days in (value, pl.col("x")):
        with pytest.raises(InvalidOperationError, match=error):
            pl.select(x=value).select(pl.duration(days=days))
