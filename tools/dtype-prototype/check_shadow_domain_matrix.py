from datetime import date, timedelta
from decimal import Decimal
from math import pi

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def _record(shadow_report, path, *, schema=False):
    (record,) = shadow_report()["schema_records" if schema else "records"]
    assert record["source_path"] == path
    return record


def _three_way(record, expected):
    assert record["diagnostic_kind"] is None
    assert record["oracle"] == record["planned"] == record["actual"] == expected
    assert record["plan_matches"] is record["actual_matches"] is True


@pytest.mark.parametrize(
    ("dtype", "expected"),
    [
        (pl.Float16, "Float16"),
        (pl.Float32, "Float32"),
        (pl.Float64, "Float64"),
        (pl.Int8, "Float64"),
        (pl.UInt64, "Float64"),
    ],
)
def test_sin_dispatches_by_storage_width_not_null_values(
    shadow_report, dtype, expected
):
    q = pl.LazyFrame({"x": [None, 0]}, schema={"x": dtype}).select(
        out=pl.col("x").sin()
    )
    assert q.collect()["out"].to_list() == [None, 0.0]
    _three_way(_record(shadow_report, "Expr.Function.Trigonometry.Sin"), expected)


@pytest.mark.parametrize(
    ("expr", "variant", "dtype", "value", "expected_dtype", "expected_value"),
    [
        (pl.col("x").abs(), "Abs", pl.UInt128, 2**127, "UInt128", 2**127),
        (
            pl.col("x").abs(),
            "Abs",
            pl.Duration("ms"),
            timedelta(milliseconds=-3),
            {"Duration": "ms"},
            timedelta(milliseconds=3),
        ),
        (-pl.col("x"), "Negate", pl.Int8, -9, "Int8", 9),
        (pl.col("x").exp(), "Exp", pl.Boolean, False, "Float64", 1.0),
        (pl.col("x").exp(), "Exp", pl.Float16, 0.0, "Float16", 1.0),
        (
            pl.col("x").sign(),
            "Sign",
            pl.Decimal(1, 1),
            Decimal("-0.9"),
            {"Decimal": [2, 1]},
            Decimal("-1.0"),
        ),
    ],
)
def test_standalone_numeric_distinct_domains(
    shadow_report, expr, variant, dtype, value, expected_dtype, expected_value
):
    q = pl.LazyFrame({"x": [value, None]}, schema={"x": dtype}).select(out=expr)
    assert q.collect()["out"].to_list() == [expected_value, None]
    _three_way(_record(shadow_report, f"Expr.Function.{variant}"), expected_dtype)


def test_arctan2_castable_string_is_not_an_invalid_domain(shadow_report):
    q = pl.LazyFrame(
        {"y": [1.0], "x": ["1"]}, schema={"y": pl.Float32, "x": pl.String}
    ).select(out=pl.arctan2("y", "x"))
    assert q.collect()["out"].item() == pytest.approx(pi / 4)
    r = _record(shadow_report, "Expr.Function.Atan2")
    assert r["diagnostic_kind"] == "Unsupported"
    assert r["oracle"] is None
    assert r["planned"] == r["actual"] == "Float32"


def test_root_does_not_infer_a_scalar_cast_for_nested_input(shadow_report):
    q = pl.LazyFrame({"x": [[9]]}, schema={"x": pl.List(pl.Int16)}).select(
        out=pl.col("x").sqrt()
    )
    with pytest.raises(pl.exceptions.InvalidOperationError, match="cannot cast List"):
        q.collect()
    r = _record(shadow_report, "Expr.Function.Pow.Sqrt")
    assert r["diagnostic_kind"] == "Unsupported"
    assert r["oracle"] is r["actual"] is None


def test_decimal_sign_overflow_is_a_value_failure(shadow_report):
    q = pl.LazyFrame(
        {"x": [Decimal("1e-38")]}, schema={"x": pl.Decimal(38, 38)}
    ).select(out=pl.col("x").sign())
    with pytest.raises(pl.exceptions.ComputeError, match="doesn't fit its type"):
        q.collect()
    r = _record(shadow_report, "Expr.Function.Sign")
    assert r["diagnostic_kind"] is None
    assert r["oracle"] == r["planned"] == {"Decimal": [38, 38]}
    assert r["phase"] == "planned"
    assert r["actual"] is None


@pytest.mark.parametrize(
    ("dtype", "method", "variant", "values", "expected"),
    [
        (pl.Int128, "count_ones", "CountOnes", [-1, 0, None], [128, 0, None]),
        (
            pl.UInt128,
            "trailing_zeros",
            "TrailingZeros",
            [2**127, 0, None],
            [127, 128, None],
        ),
        (
            pl.Boolean,
            "leading_zeros",
            "LeadingZeros",
            [True, False, None],
            [0, 1, None],
        ),
        (pl.UInt16, "count_zeros", "CountZeros", [None, None], [None, None]),
    ],
)
def test_bit_counts_have_fixed_result_but_native_input_width(
    shadow_report, dtype, method, variant, values, expected
):
    q = pl.LazyFrame({"x": values}, schema={"x": dtype}).select(
        out=getattr(pl.col("x"), f"bitwise_{method}")()
    )
    assert q.collect()["out"].to_list() == expected
    _three_way(_record(shadow_report, f"Expr.Function.Bitwise.{variant}"), "UInt32")


@pytest.mark.parametrize(
    ("dtype", "value"),
    [
        (pl.Float16, 0.0),
        (pl.Duration("ms"), timedelta(milliseconds=1)),
        (pl.Enum(["low", "high"]), "low"),
    ],
)
def test_bit_count_rejects_non_integer_logical_dtype(shadow_report, dtype, value):
    q = pl.LazyFrame({"x": [value]}, schema={"x": dtype}).select(
        out=pl.col("x").bitwise_count_ones()
    )
    with pytest.raises(pl.exceptions.InvalidOperationError):
        q.collect_schema()
    r = _record(shadow_report, "Expr.Function.Bitwise.CountOnes", schema=True)
    assert r["diagnostic_kind"] == "Invalid"
    assert r["oracle"] is r["planned"] is None


def test_nested_alias_does_not_replace_original_expression_identity(shadow_report):
    q = pl.LazyFrame({"x": [0.0, pi / 2]}, schema={"x": pl.Float32}).select(
        pl.col("x").sin().alias("trig").slice(1).alias("inner").alias("out")
    )
    assert q.collect()["out"].to_list() == pytest.approx([1.0])
    r = _record(shadow_report, "Expr.Slice")
    _three_way(r, "Float32")
    assert r["output"] == "out"
    assert r["aliases"] == ["out", "inner"]
    child, offset, length = r["inputs"]
    assert child["operation"] == "sin"
    assert child["aliases"] == ["trig"]
    assert child["oracle"] == "Float32"
    assert offset == {"int": "1"}
    assert length == {"typed": "Null"}


@pytest.mark.parametrize(
    ("expr", "path", "values"),
    [
        (pl.col("x").sort(nulls_last=True), "Expr.Sort", ["high", "low", None]),
        (pl.col("x").sort_by("key"), "Expr.SortBy", ["high", None, "low"]),
        (pl.col("x").get(-1), "Expr.Gather", ["high"]),
        (pl.col("x").filter("keep"), "Expr.Filter", ["high"]),
        (pl.col("x").explode(), "Expr.Explode", ["low", None, "high"]),
    ],
)
def test_selection_preserves_enum_domain_and_order(shadow_report, expr, path, values):
    dtype = pl.Enum(["high", "low"])
    q = pl.LazyFrame(
        {"x": ["low", None, "high"], "key": [2, 1, 0], "keep": [None, False, True]},
        schema={"x": dtype, "key": pl.UInt8, "keep": pl.Boolean},
    ).select(out=expr)
    out = q.collect()["out"]
    assert out.to_list() == values
    assert out.dtype == dtype
    _three_way(_record(shadow_report, path), {"Enum": ["high", "low"]})


@pytest.mark.parametrize(
    ("input_dtype", "values", "expected", "metadata"),
    [
        (
            pl.List(pl.Date),
            [[date(1970, 1, 2)], [], None],
            [date(1970, 1, 2), None, None],
            "Date",
        ),
        (pl.Array(pl.Float32, 2), [[1.0, 2.0], None], [1.0, 2.0, None], "Float32"),
    ],
)
def test_explode_removes_exactly_one_container(
    shadow_report, input_dtype, values, expected, metadata
):
    q = pl.LazyFrame({"x": values}, schema={"x": input_dtype}).select(
        out=pl.col("x").explode(empty_as_null=True, keep_nulls=True)
    )
    assert q.collect()["out"].to_list() == expected
    _three_way(_record(shadow_report, "Expr.Explode"), metadata)


def test_len_of_empty_input_uses_index_feature_width(shadow_report):
    index_dtype = pl.get_index_type()
    metadata = {pl.UInt32: "UInt32", pl.UInt64: "UInt64"}[index_dtype]
    q = pl.LazyFrame({"x": []}, schema={"x": pl.Int16}).select(out=pl.len())
    assert q.collect()["out"].to_list() == [0]
    r = _record(shadow_report, "Expr.Len")
    _three_way(r, metadata)
    assert r["inputs"] == []


def test_slice_rejects_a_float_offset_even_when_value_is_integral(shadow_report):
    q = pl.LazyFrame({"x": [4, 5]}).select(
        out=pl.col("x").slice(pl.lit(1.0, pl.Float64), 1)
    )
    with pytest.raises(
        pl.exceptions.InvalidOperationError, match="offset must be integral"
    ):
        q.collect_schema()
    r = _record(shadow_report, "Expr.Slice", schema=True)
    assert r["diagnostic_kind"] == "Invalid"
    assert r["diagnostic"] == "operand[1]: slice offset must be integral"
    assert r["oracle"] is r["planned"] is None


def test_gather_bounds_are_value_level(shadow_report):
    lf = pl.LazyFrame(
        {"x": [date(1970, 1, 1), date(1970, 1, 2)], "i": [1, 9]},
        schema={"x": pl.Date, "i": pl.UInt16},
    )
    q = lf.select(out=pl.col("x").gather("i", null_on_oob=True))
    assert q.collect()["out"].to_list() == [date(1970, 1, 2), None]
    with pytest.raises(
        pl.exceptions.OutOfBoundsError, match="gather indices are out of bounds"
    ):
        lf.select(out=pl.col("x").gather("i")).collect()
    returned, failed = shadow_report()["records"]
    for r in (returned, failed):
        assert r["source_path"] == "Expr.Gather"
        assert r["diagnostic_kind"] is None
        assert r["oracle"] == r["planned"] == "Date"
    assert returned["actual"] == "Date"
    assert failed["phase"] == "planned"
    assert failed["actual"] is None


def test_sin_null_dtype_is_rejected_after_planning(shadow_report):
    q = pl.LazyFrame({"x": [None]}, schema={"x": pl.Null}).select(out=pl.col("x").sin())
    with pytest.raises(pl.exceptions.InvalidOperationError, match="trigonometry"):
        q.collect()
    r = _record(shadow_report, "Expr.Function.Trigonometry.Sin")
    assert r["inputs"] == [{"column": "x", "dtype": "Null"}]
    assert r["diagnostic_kind"] == "Invalid"
    assert r["diagnostic"] == "operand[0]: expected a primitive numeric operand"
    assert r["phase"] == "planned"
    assert r["planned"] == "Float64"
    assert r["oracle"] is r["actual"] is None


def test_gather_float_index_is_rejected_after_planning(shadow_report):
    q = pl.LazyFrame(
        {"x": [10], "i": [0.0]}, schema={"x": pl.Int16, "i": pl.Float64}
    ).select(out=pl.col("x").gather("i"))
    with pytest.raises(
        pl.exceptions.InvalidOperationError, match="expected integers as index"
    ):
        q.collect()
    r = _record(shadow_report, "Expr.Gather")
    assert r["inputs"] == [
        {"column": "x", "dtype": "Int16"},
        {"column": "i", "dtype": "Float64"},
    ]
    assert r["parameters"] == {"returns_scalar": False, "null_on_oob": False}
    assert r["diagnostic_kind"] == "Invalid"
    assert r["diagnostic"] == "operand[1]: gather index must be integral"
    assert r["phase"] == "planned"
    assert r["planned"] == "Int16"
    assert r["oracle"] is r["actual"] is None
