from decimal import Decimal
from math import pi

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


@pytest.mark.parametrize(
    ("name", "input_value", "input_dtype", "expected", "metadata"),
    [
        ("cos", 0, pl.Int16, 1, "Float64"),
        ("cot", pi / 4, pl.Float64, 1, "Float64"),
        ("sin", 0, pl.Float16, 0, "Float16"),
        ("tan", 0, pl.Float32, 0, "Float32"),
        ("arccos", 0, pl.Int32, pi / 2, "Float64"),
        ("arcsin", 1, pl.Float32, pi / 2, "Float32"),
        ("arctan", 1, pl.Float64, pi / 4, "Float64"),
        ("cosh", 0, pl.Float32, 1, "Float32"),
        ("sinh", 0, pl.Float64, 0, "Float64"),
        ("tanh", 0, pl.Int32, 0, "Float64"),
        ("arccosh", 1, pl.Float32, 0, "Float32"),
        ("arcsinh", 0, pl.Float64, 0, "Float64"),
        ("arctanh", 0, pl.Float32, 0, "Float32"),
        ("degrees", pi / 2, pl.Float32, 90, "Float32"),
        ("radians", 180, pl.Int32, pi, "Float64"),
    ],
)
def test_trig_width(shadow_report, name, input_value, input_dtype, expected, metadata):
    expr = getattr(pl.col("x"), name)()
    query = pl.LazyFrame({"x": [input_value]}, schema={"x": input_dtype}).select(
        out=expr
    )
    assert query.collect()["out"].item() == pytest.approx(expected)
    (r,) = shadow_report()["records"]
    assert r["operation"] == name
    assert r["family"] == "math"
    assert r["oracle"] == r["planned"] == r["actual"] == metadata
    assert r["plan_matches"] is r["actual_matches"] is True


@pytest.mark.parametrize(
    ("y", "x", "metadata", "value"),
    [
        ("single", "double", "Float32", 3 * pi / 4),
        ("double", "single", "Float64", -pi / 4),
        ("single", "integer", "Float32", pi / 4),
        ("integer", "single", "Float64", pi / 4),
        (pl.lit(1), "double", "Float64", 3 * pi / 4),
        ("single", pl.lit(-1), "Float32", 3 * pi / 4),
    ],
)
def test_arctan2_left_width(shadow_report, y, x, metadata, value):
    query = pl.LazyFrame(
        {"single": [1.0], "double": [-1.0], "integer": [1]},
        schema={"single": pl.Float32, "double": pl.Float64, "integer": pl.Int16},
    ).select(out=pl.arctan2(y, x))
    assert query.collect()["out"].item() == pytest.approx(value)
    (r,) = shadow_report()["records"]
    assert r["operation"] == "arctan2"
    assert r["oracle"] == r["planned"] == r["actual"] == metadata


@pytest.mark.parametrize(
    ("base", "exponent", "metadata", "value"),
    [
        (pl.col("i"), pl.col("j"), "Int16", 9),
        (pl.col("j"), pl.col("i"), "UInt8", 8),
        (pl.col("i"), pl.col("f"), "Float32", 9),
        (pl.col("f"), pl.col("i"), "Float32", 8),
        (pl.col("f"), pl.col("d"), "Float32", 8),
        (pl.col("d"), pl.col("f"), "Float64", 9),
        (pl.col("i"), pl.lit(2), "Int16", 9),
        (pl.lit(2), pl.col("i"), "Int32", 8),
        (pl.lit(2**31), pl.col("one"), "Int64", 2**31),
        (pl.col("i"), pl.lit(2.0, pl.Float32), "Float32", 9),
        (pl.col("f"), pl.lit(-1), "Float32", 0.5),
    ],
)
def test_pow_width_and_literal_order(shadow_report, base, exponent, metadata, value):
    query = pl.LazyFrame(
        {"i": [3], "j": [2], "f": [2.0], "d": [3.0], "one": [1]},
        schema={
            "i": pl.Int16,
            "j": pl.UInt8,
            "f": pl.Float32,
            "d": pl.Float64,
            "one": pl.UInt32,
        },
    ).select(out=base.pow(exponent))
    assert query.collect()["out"].item() == value
    (r,) = shadow_report()["records"]
    assert r["operation"] == "pow"
    assert r["oracle"] == r["planned"] == r["actual"] == metadata


@pytest.mark.parametrize(
    ("name", "dtype", "input_value", "metadata", "value"),
    [
        ("sqrt", pl.Float16, 9.0, "Float16", 3),
        ("sqrt", pl.Boolean, True, "Float64", 1),
        ("sqrt", pl.Decimal(4, 2), Decimal("2.25"), "Float64", 1.5),
        ("cbrt", pl.Float32, -8.0, "Float32", -2),
        ("cbrt", pl.Int32, 8, "Float64", 2),
    ],
)
def test_root_casts(shadow_report, name, dtype, input_value, metadata, value):
    expr = getattr(pl.col("x"), name)()
    result = (
        pl.LazyFrame({"x": [input_value]}, schema={"x": dtype})
        .select(out=expr)
        .collect()
    )
    assert result["out"].item() == pytest.approx(value)
    (r,) = shadow_report()["records"]
    assert r["operation"] == name
    assert r["oracle"] == r["planned"] == r["actual"] == metadata


def test_negative_integer_power_is_a_value_error(shadow_report):
    query = pl.LazyFrame({"x": [2]}, schema={"x": pl.Int16}).select(
        out=pl.col("x").pow(-1)
    )
    with pytest.raises(
        pl.exceptions.InvalidOperationError, match="negative integer power"
    ):
        query.collect()
    (r,) = shadow_report()["records"]
    assert r["operation"] == "pow"
    assert r["inputs"][1] == {"int": "-1"}
    assert r["diagnostic_kind"] is None
    assert r["oracle"] == r["planned"] == "Int16"
    assert r["actual"] is None


def test_dynamic_float_power_does_not_count_as_typed(shadow_report):
    query = pl.LazyFrame({"x": [2.0]}, schema={"x": pl.Float32}).select(
        out=pl.col("x").pow(2.0)
    )
    assert query.collect()["out"].item() == 4.0
    (r,) = shadow_report()["records"]
    assert r["operation"] == "pow"
    assert r["diagnostic_kind"] == "Unsupported"
    assert r["oracle"] is None
    assert r["planned"] == r["actual"] == "Float32"
