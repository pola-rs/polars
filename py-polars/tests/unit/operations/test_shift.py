from __future__ import annotations

from contextlib import nullcontext
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any
from zoneinfo import ZoneInfo

import pytest

import polars as pl
from polars.exceptions import ComputeError, SchemaError, ShapeError
from polars.testing import assert_frame_equal, assert_series_equal


def test_shift() -> None:
    a = pl.Series("a", [1, 2, 3])
    assert_series_equal(a.shift(1), pl.Series("a", [None, 1, 2]))
    assert_series_equal(a.shift(-1), pl.Series("a", [2, 3, None]))
    assert_series_equal(a.shift(-2), pl.Series("a", [3, None, None]))
    assert_series_equal(a.shift(-1, fill_value=10), pl.Series("a", [2, 3, 10]))


def test_shift_object() -> None:
    a = pl.Series("a", [1, 2, 3], dtype=pl.Object)
    assert a.shift(1).to_list() == [None, 1, 2]
    assert a.shift(-1).to_list() == [2, 3, None]
    assert a.shift(-2, fill_value=pl.lit(0, dtype=pl.Object)).to_list() == [3, 0, 0]
    assert a.shift(1).dtype == pl.Object


def test_shift_frame(fruits_cars: pl.DataFrame) -> None:
    df = pl.DataFrame({"a": [1, 2, 3, 4, 5], "b": [1, 2, 3, 4, 5]})
    out = df.select(pl.col("a").shift(1))
    assert_series_equal(out["a"], pl.Series("a", [None, 1, 2, 3, 4]))

    res = fruits_cars.lazy().shift(2).collect()

    expected = pl.DataFrame(
        {
            "A": [None, None, 1, 2, 3],
            "fruits": [None, None, "banana", "banana", "apple"],
            "B": [None, None, 5, 4, 3],
            "cars": [None, None, "beetle", "audi", "beetle"],
        }
    )
    assert_frame_equal(res, expected)

    # negative value
    res = fruits_cars.lazy().shift(-2).collect()
    for rows in [3, 4]:
        for cols in range(4):
            assert res[rows, cols] is None


def test_shift_fill_value() -> None:
    ldf = pl.LazyFrame({"a": [1, 2, 3, 4, 5], "b": [1, 2, 3, 4, 5]})

    # use exprs
    with pytest.deprecated_call():
        out = ldf.with_columns(
            pl.col("a").shift(n=-2, fill_value=pl.col("b").mean())
        ).collect()
    assert not out["a"].has_nulls()

    # use df method
    with pytest.deprecated_call():
        out = ldf.shift(n=2, fill_value=pl.col("b").std()).collect()
    assert not out["a"].has_nulls()


def test_shift_expr() -> None:
    ldf = pl.LazyFrame({"a": [1, 2, 3, 4, 5], "b": [1, 2, 3, 4, 5]})

    # use exprs
    out = ldf.select(pl.col("a").shift(n=pl.col("b").min())).collect()
    assert out.to_dict(as_series=False) == {"a": [None, 1, 2, 3, 4]}

    out = ldf.select(
        pl.col("a").shift(pl.col("b").min(), fill_value=pl.col("b").max())
    ).collect()
    assert out.to_dict(as_series=False) == {"a": [5, 1, 2, 3, 4]}

    # use df method
    out = ldf.shift(pl.lit(3)).collect()
    assert out.to_dict(as_series=False) == {
        "a": [None, None, None, 1, 2],
        "b": [None, None, None, 1, 2],
    }
    out = ldf.shift(pl.lit(2), fill_value=pl.col("b").max()).collect()
    assert out.to_dict(as_series=False) == {"a": [5, 5, 1, 2, 3], "b": [5, 5, 1, 2, 3]}


def test_shift_categorical() -> None:
    df = pl.Series("a", ["a", "b"], dtype=pl.Categorical).to_frame()

    s = df.with_columns(pl.col("a").shift(fill_value="c"))["a"]
    assert s.dtype == pl.Categorical
    assert s.to_list() == ["c", "a"]


def test_shift_frame_with_fill() -> None:
    df = pl.DataFrame(
        {
            "foo": [1, 2, 3],
            "bar": [6, 7, 8],
            "ham": ["a", "b", "c"],
        }
    )
    with pytest.deprecated_call():
        result = df.shift(fill_value=0)
    expected = pl.DataFrame(
        {
            "foo": [0, 1, 2],
            "bar": [0, 6, 7],
            "ham": ["0", "a", "b"],
        }
    )
    assert_frame_equal(result, expected)


def test_shift_fill_value_group_logicals() -> None:
    df = pl.DataFrame(
        [
            (date(2001, 1, 2), "A"),
            (date(2001, 1, 3), "A"),
            (date(2001, 1, 4), "A"),
            (date(2001, 1, 3), "B"),
            (date(2001, 1, 4), "B"),
        ],
        schema=["d", "s"],
        orient="row",
    )
    result = df.select(pl.col("d").shift(fill_value=pl.col("d").max(), n=-1).over("s"))

    assert result.dtypes == [pl.Date]


def test_shift_n_nonscalar() -> None:
    df = pl.DataFrame(
        {
            "a": [1, 2, 3],
            "b": [4, 5, 6],
        }
    )
    with pytest.raises(
        ShapeError,
        match="'n' must be a scalar value",
    ):
        # Note: Expressions are not in the signature for `n`, but they work.
        # We can still verify that n is scalar up-front.
        df.shift(pl.col("b"), fill_value=1)  # type: ignore[arg-type]

    with pytest.raises(
        ShapeError,
        match="'n' must be a scalar value",
    ):
        df.select(pl.col("a").shift(pl.col("b"), fill_value=1))


def test_shift_fill_value_nonscalar() -> None:
    df = pl.DataFrame(
        {
            "a": [1, 2, 3],
            "b": [4, 5, 6],
        }
    )
    with pytest.raises(
        ShapeError,
        match="'fill_value' must be a scalar value",
    ):
        df.shift(1, fill_value=pl.col("b"))

    with pytest.raises(
        ShapeError,
        match="'fill_value' must be a scalar value",
    ):
        df.select(pl.col("a").shift(1, fill_value=pl.col("b")))


def test_shift_array_list_eval_24672() -> None:
    s = pl.Series([[[1], [2], [3]]], dtype=pl.List(pl.Array(pl.Int64, 1)))
    expected = pl.Series([[None, [1], [2]]], dtype=pl.List(pl.Array(pl.Int64, 1)))
    out = s.list.eval(pl.element().shift())
    assert_series_equal(expected, out)


def test_streaming_shift_25226() -> None:
    df = pl.DataFrame({"a": [1, 2, 3, 4]})

    q = df.lazy().with_columns(b=pl.col("a").shift(), c=pl.col("a").min())
    assert_frame_equal(
        q.collect(),
        df.with_columns(b=pl.Series([None, 1, 2, 3]), c=pl.lit(1, pl.Int64)),
    )

    q = df.lazy().with_columns(b=pl.col("a").shift(n=-1), c=pl.col("a").min())
    assert_frame_equal(
        q.collect(),
        df.with_columns(b=pl.Series([2, 3, 4, None]), c=pl.lit(1, pl.Int64)),
    )


def test_streaming_shift_with_head_26098() -> None:
    df = pl.DataFrame({"a": [1, 2, 3]})

    q = df.lazy().select(pl.col("a").shift(-1)).head(1)
    assert_frame_equal(
        q.collect(engine="streaming"),
        pl.DataFrame({"a": [2]}),
    )


@pytest.mark.parametrize("n", [3, -3])
@pytest.mark.parametrize("length", [0, 2])
@pytest.mark.parametrize(
    ("values", "fill_value", "dtype"),
    [
        ([{"a": 1}, {"a": 2}], {"a": 0}, pl.Struct({"a": pl.Int64})),
        (["x", "y"], "z", pl.Enum(["x", "y", "z"])),
    ],
)
def test_shift_and_fill_n_exceeds_len(
    n: int, length: int, values: list[Any], fill_value: Any, dtype: pl.DataType
) -> None:
    df = pl.DataFrame({"s": pl.Series(values[:length], dtype=dtype)})
    out = df.select(pl.col("s").shift(n, fill_value=pl.lit(fill_value, dtype=dtype)))
    expected = pl.DataFrame({"s": pl.Series([fill_value] * length, dtype=dtype)})
    assert_frame_equal(out, expected)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize(
    ("fill_value", "expected", "dtype", "deprecated"),
    [
        (Decimal("1.25"), [Decimal("1.25"), Decimal("1.25")], pl.Decimal(38, 2), False),
        (Decimal("1.2"), [Decimal("1.20"), Decimal("1.25")], pl.Decimal(38, 2), True),
        (7, [Decimal("7.00"), Decimal("1.25")], pl.Decimal(38, 2), False),
        (
            pl.col("s").last(),
            [Decimal("2.50"), Decimal("1.25")],
            pl.Decimal(38, 2),
            False,
        ),
        (
            pl.lit(Decimal("1.2345"), dtype=pl.Decimal(10, 4)),
            [Decimal("1.2345"), Decimal("1.2500")],
            pl.Decimal(38, 4),
            True,
        ),
    ],
)
def test_shift_fill_value_decimal_30544(
    fill_value: Any,
    expected: list[Decimal],
    dtype: pl.DataType,
    deprecated: bool,
    engine: Any,
) -> None:
    lf = pl.LazyFrame(
        {"s": pl.Series([Decimal("1.25"), Decimal("2.50")], dtype=pl.Decimal(38, 2))}
    )
    q = lf.select(pl.col("s").shift(1, fill_value=fill_value))
    with pytest.deprecated_call() if deprecated else nullcontext():
        out = q.collect(engine=engine)
    assert_frame_equal(out, pl.DataFrame({"s": pl.Series(expected, dtype=dtype)}))


@pytest.mark.parametrize(
    ("values", "fill_value", "dtype"),
    [
        (
            [[Decimal("1.25")], [Decimal("2.50")]],
            [Decimal("3.75")],
            pl.List(pl.Decimal(38, 2)),
        ),
        (
            [[{"t": datetime(2020, 1, 1)}], [{"t": datetime(2020, 1, 2)}]],
            [{"t": datetime(2021, 1, 1)}],
            pl.List(pl.Struct({"t": pl.Datetime("us")})),
        ),
    ],
)
def test_shift_fill_value_list_logical(
    values: list[Any], fill_value: list[Any], dtype: pl.DataType
) -> None:
    s = pl.Series("s", values, dtype=dtype)
    out = s.shift(1, fill_value=pl.lit(fill_value, dtype=dtype))
    assert_series_equal(out, pl.Series("s", [fill_value, values[0]], dtype=dtype))


def test_shift_fill_value_other_time_zone_31073() -> None:
    lf = pl.LazyFrame(
        {"a": [datetime(2020, 1, 1), None]},
        schema={"a": pl.Datetime("us", "UTC")},
    )
    fill = pl.lit(datetime(2000, 1, 1), dtype=pl.Datetime("us", "UTC"))
    a_ams = pl.col("a").dt.convert_time_zone("Europe/Amsterdam")
    tz = ZoneInfo("Europe/Amsterdam")
    dtype = pl.Datetime("us", "Europe/Amsterdam")

    out = lf.select(a_ams.shift(fill_value=fill)).collect()
    expected = pl.DataFrame(
        {"a": [datetime(2000, 1, 1, 1, tzinfo=tz), datetime(2020, 1, 1, 1, tzinfo=tz)]},
        schema={"a": dtype},
    )
    assert_frame_equal(out, expected)

    out = lf.with_columns(b=a_ams.max().shift(fill_value=fill)).collect()
    expected = pl.DataFrame(
        {
            "a": [datetime(2020, 1, 1, tzinfo=UTC), None],
            "b": [datetime(2000, 1, 1, 1, tzinfo=tz)] * 2,
        },
        schema={"a": pl.Datetime("us", "UTC"), "b": dtype},
    )
    assert_frame_equal(out, expected)


def test_shift_fill_value_cast_to_input_dtype_31073() -> None:
    s = pl.Series("a", [datetime(2020, 1, 1), None], dtype=pl.Datetime("ns"))
    out = s.shift(1, fill_value=datetime(2000, 1, 1))
    expected = pl.Series(
        "a", [datetime(2000, 1, 1), datetime(2020, 1, 1)], dtype=pl.Datetime("ns")
    )
    assert_series_equal(out, expected)

    s = pl.Series("a", [Decimal("1.50"), None], dtype=pl.Decimal(10, 2))
    out = s.shift(1, fill_value=7)
    expected = pl.Series(
        "a", [Decimal("7.00"), Decimal("1.50")], dtype=pl.Decimal(10, 2)
    )
    assert_series_equal(out, expected)


def test_shift_fill_value_supertype_deprecated_31073() -> None:
    s = pl.Series("a", [1, 2], dtype=pl.Int8)
    with pytest.deprecated_call(match="will raise an error in 3.0"):
        out = s.shift(1, fill_value=1.5)
    assert_series_equal(out, pl.Series("a", [1.5, 1.0], dtype=pl.Float64))


def test_shift_fill_value_no_supertype_31073() -> None:
    s = pl.Series("a", [1, 2])
    with pytest.raises(SchemaError, match="failed to determine supertype"):
        s.shift(1, fill_value=b"x")


def test_shift_fill_value_array_with_list_fill_31073() -> None:
    s = pl.Series("a", [[1], [2]], dtype=pl.Array(pl.Int64, 1))
    out = s.shift(1, fill_value=pl.lit([7]))
    expected = pl.Series("a", [[7], [1]], dtype=pl.Array(pl.Int64, 1))
    assert_series_equal(out, expected)


def test_shift_fill_value_float_literal_keeps_float32_31073(
    recwarn: pytest.WarningsRecorder,
) -> None:
    s = pl.Series("a", [1.5, 2.5], dtype=pl.Float32)
    expected = pl.Series("a", [0.1, 1.5], dtype=pl.Float32)
    assert_series_equal(s.shift(1, fill_value=0.1), expected)
    assert len(recwarn) == 0


def test_shift_fill_value_datetime_literal_time_unit_31073(
    recwarn: pytest.WarningsRecorder,
) -> None:
    fill = datetime(2021, 1, 1, 12)
    s = pl.Series("a", [datetime(2020, 1, 1), None], dtype=pl.Datetime("ns"))
    expected = pl.Series("a", [fill, datetime(2020, 1, 1)], dtype=pl.Datetime("ns"))
    assert_series_equal(s.shift(1, fill_value=fill), expected)
    assert len(recwarn) == 0

    s = pl.Series("a", [datetime(2020, 1, 1), None], dtype=pl.Datetime("ms"))
    with pytest.deprecated_call(match="will raise an error in 3.0"):
        out = s.shift(1, fill_value=fill)
    expected = pl.Series("a", [fill, datetime(2020, 1, 1)], dtype=pl.Datetime("ms"))
    assert_series_equal(out, expected)


@pytest.mark.parametrize(
    "values",
    [
        pl.Series([1, 2, None, 4, 5, 6]),
        pl.Series(["a", None, "a string of more than 12 bytes", "d", "e", "f"]),
        pl.Series([True, None, False, True, True, False]),
        pl.Series([[1], [], None, [4, 5], [None], [6]]),
        pl.Series([{"x": 1}, None, {"x": None}, {"x": 4}, {"x": 5}, {"x": 6}]),
        pl.Series(["a", "b", None, "a", "b", "a"], dtype=pl.Categorical),
    ],
    ids=lambda s: str(s.dtype.base_type()),
)
@pytest.mark.parametrize("n", [0, 1, -1, 2, -2, 5, -5, 2**63 - 1, -(2**63)])
def test_shift_in_groups(values: pl.Series, n: int) -> None:
    def shifted(v: list[Any], n: int) -> list[Any]:
        k = min(abs(n), len(v))
        return [None] * k + v[: len(v) - k] if n >= 0 else v[k:] + [None] * k

    groups = ["b", "a", "b", "b", "c", "a"]
    df = pl.DataFrame({"g": groups, "v": values})
    v = values.to_list()
    per_group = {
        g: shifted([x for x, y in zip(v, groups, strict=True) if y == g], n)
        for g in "abc"
    }
    out = df.group_by("g", maintain_order=True).agg(pl.col("v").shift(n))
    assert out.schema["v"] == pl.List(values.dtype)
    assert dict(out.iter_rows()) == per_group

    rows = {g: iter(x) for g, x in per_group.items()}
    out_over = df.select(pl.col("v").shift(n).over("g"))["v"]
    assert out_over.dtype == values.dtype
    assert out_over.to_list() == [next(rows[g]) for g in groups]


def test_shift_in_groups_n_per_group() -> None:
    df = pl.DataFrame({"g": [1, 1, 1, 2, 2, 3], "v": [1, 2, 3, 4, 5, 6]})
    gb = df.group_by("g", maintain_order=True)
    assert gb.agg(pl.col("v").shift(pl.col("g").first() - 2))["v"].to_list() == [
        [2, 3, None],
        [4, 5],
        [None],
    ]
    # Some groups are empty after the filter.
    assert gb.agg(pl.col("v").filter(pl.col("v") > 3).shift(1))["v"].to_list() == [
        [],
        [None, 4],
        [None],
    ]
    assert gb.agg(
        literal=pl.lit(5).shift(0), agg=pl.col("v").sum().shift(1)
    ).rows() == [(1, 5, None), (2, 5, None), (3, 5, None)]
    with pytest.raises(ComputeError, match="must not be null"):
        gb.agg(pl.col("v").shift(pl.lit(None, dtype=pl.Int64)))
    gathered = pl.col("v").gather(pl.col("g"), null_on_oob=True)
    assert df.clear().group_by("g").agg(gathered.shift(1)).schema == {
        "g": pl.Int64,
        "v": pl.List(pl.Int64),
    }


def test_shift_series_literal_in_groups() -> None:
    gb = pl.DataFrame({"g": [1, 1, 2]}).group_by("g", maintain_order=True)
    out = gb.agg(
        many=pl.lit(pl.Series([1, 2, 3])).shift(1),
        one=pl.lit(pl.Series([1])).shift(0),
        empty=pl.lit(pl.Series([], dtype=pl.Int64)).shift(1),
    )
    assert out.rows() == [(g, [None, 1, 2], [1], []) for g in (1, 2)]


def test_shift_list_scalar_in_groups() -> None:
    df = pl.DataFrame({"g": [1, 1], "s": [{"x": [1, 2]}, {"x": [3, 4]}]})
    out = df.group_by("g").agg(
        pl.col("s").first().struct.with_fields(pl.field("x").shift(1))
    )
    assert out.rows() == [(1, {"x": None})]


def test_shift_in_groups_fast_explode() -> None:
    gb = pl.DataFrame({"g": [1, 1, 2], "v": [1, 2, 3]}).group_by("g")
    out = gb.agg(
        shift=pl.col("v").shift().abs().shift(),
        gather=pl.col("v").gather(pl.int_range(pl.len())),
        empty=pl.col("v").filter(pl.col("v") < 3).shift(),
    )
    assert out["shift"].flags["FAST_EXPLODE"]
    assert out["gather"].flags["FAST_EXPLODE"]
    assert not out["empty"].flags["FAST_EXPLODE"]


def test_shift_object_over() -> None:
    df = pl.DataFrame(
        {"g": [1, 1, 2], "v": pl.Series([{1}, {2}, {3}], dtype=pl.Object)}
    )
    out = df.select(pl.col("v").shift(1).over("g"))
    assert out["v"].to_list() == [None, {1}, None]
