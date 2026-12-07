import io
import json
from datetime import date
from decimal import Decimal
from math import log

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


@pytest.mark.parametrize(
    ("expr", "operation", "input_value", "dtype", "metadata", "value"),
    [
        (pl.col("x").abs(), "abs", -7, pl.Int16, "Int16", 7),
        (-pl.col("x"), "negate", 7, pl.Int32, "Int32", -7),
        (
            pl.col("x").sign(),
            "sign",
            Decimal("0.99"),
            pl.Decimal(2, 2),
            {"Decimal": [3, 2]},
            Decimal("1.00"),
        ),
        (
            pl.col("x").round(),
            "round",
            Decimal("0.99"),
            pl.Decimal(2, 2),
            {"Decimal": [3, 2]},
            Decimal("1.00"),
        ),
        (
            pl.col("x").round(mode="to_zero"),
            "round",
            Decimal("-0.99"),
            pl.Decimal(2, 2),
            {"Decimal": [2, 2]},
            Decimal("0.00"),
        ),
        (
            pl.col("x").round_sig_figs(2),
            "round_sig_figs",
            Decimal("1.24"),
            pl.Decimal(3, 2),
            {"Decimal": [4, 2]},
            Decimal("1.20"),
        ),
        (
            pl.col("x").truncate(1),
            "truncate",
            Decimal("-0.99"),
            pl.Decimal(2, 2),
            {"Decimal": [2, 2]},
            Decimal("-0.90"),
        ),
        (
            pl.col("x").floor(),
            "floor",
            Decimal("-0.01"),
            pl.Decimal(2, 2),
            {"Decimal": [3, 2]},
            Decimal("-1.00"),
        ),
        (
            pl.col("x").ceil(),
            "ceil",
            Decimal("0.01"),
            pl.Decimal(2, 2),
            {"Decimal": [3, 2]},
            Decimal("1.00"),
        ),
        (pl.col("x").log1p(), "log1p", 1, pl.Int16, "Float64", log(2)),
        (pl.col("x").exp(), "exp", 0.0, pl.Float16, "Float16", 1.0),
        (pl.col("x").erf(), "erf", 0.0, pl.Float32, "Float32", 0.0),
        (pl.col("x").erfc(), "erfc", 0, pl.Int16, "Float64", 1.0),
        (pl.col("x").lower_bound(), "lower_bound", 0, pl.Int16, "Int16", -(2**15)),
        (
            pl.col("x").upper_bound(),
            "upper_bound",
            date(1970, 1, 1),
            pl.Date,
            "Int32",
            2**31 - 1,
        ),
        (pl.col("x").clip(1, 4), "clip", 5, pl.Int16, "Int16", 4),
        (pl.col("x").clip(lower_bound=1), "clip_min", -3, pl.Int16, "Int16", 1),
        (pl.col("x").clip(upper_bound=4), "clip_max", 5, pl.Int16, "Int16", 4),
    ],
)
def test_standalone_numeric_results(
    shadow_report, expr, operation, input_value, dtype, metadata, value
):
    q = pl.LazyFrame({"x": [input_value]}, schema={"x": dtype}).select(out=expr)
    observed = q.collect()["out"].item()
    assert observed == (pytest.approx(value) if isinstance(value, float) else value)
    (r,) = shadow_report()["records"]
    assert r["operation"] == operation
    assert r["family"] == "numeric"
    assert r["oracle"] == r["planned"] == r["actual"] == metadata
    assert r["plan_matches"] is r["actual_matches"] is True


def test_entropy_preserves_float_width(shadow_report):
    q = pl.LazyFrame({"x": [1.0, 1.0]}, schema={"x": pl.Float32}).select(
        out=pl.col("x").entropy(base=2, normalize=True)
    )
    assert q.collect()["out"].to_list() == [1.0]
    (r,) = shadow_report()["records"]
    assert r["operation"] == "entropy"
    assert r["parameters"] == {"base": 2.0, "normalize": True}
    assert r["oracle"] == r["planned"] == r["actual"] == "Float32"


@pytest.mark.parametrize(
    ("expr", "operation", "metadata", "value"),
    [
        (pl.col("f").log("d"), "log", "Float32", 2.0),
        (pl.col("d").log("f"), "log", "Float64", 0.5),
        (pl.col("f").log(2), "log", "Float32", 2.0),
        (pl.col("f").x_log_y("d", base=2), "x_log_y", "Float64", 4.0),
        (pl.col("d").x_log_y("f", base=2), "x_log_y", "Float64", 4.0),
        (pl.col("i").x_log_y("i", base=2), "x_log_y", "Float64", 2.0),
    ],
)
def test_numeric_binary_log_width(shadow_report, expr, operation, metadata, value):
    q = pl.LazyFrame(
        {"f": [4.0], "d": [2.0], "i": [2]},
        schema={"f": pl.Float32, "d": pl.Float64, "i": pl.UInt8},
    ).select(out=expr)
    assert q.collect()["out"].item() == pytest.approx(value)
    (r,) = shadow_report()["records"]
    assert r["operation"] == operation
    assert r["oracle"] == r["planned"] == r["actual"] == metadata


def arithmetic_expr(function, left, right):
    # SQL lowers to these kernels after shadow capture. Construct the original DSL nodes.
    return pl.Expr.deserialize(
        io.StringIO(
            json.dumps(
                {
                    "Function": {
                        "input": [{"Column": left}, {"Column": right}],
                        "function": function,
                    }
                }
            )
        ),
        format="json",
    )


@pytest.mark.parametrize(
    ("variant", "left", "right", "operation", "metadata", "value"),
    [
        (
            {"DecimalArith": {"op": "Mul", "scale": 2}},
            "x",
            "i",
            "decimal_mul",
            {"Decimal": [38, 2]},
            Decimal("-10.50"),
        ),
        (
            {"DecimalArith": {"op": "Div", "scale": 3}},
            "x",
            "y",
            "decimal_div",
            {"Decimal": [38, 3]},
            Decimal("-10.500"),
        ),
        (
            {"TruncArith": "Rem"},
            "x",
            "i",
            "trunc_rem",
            {"Decimal": [38, 2]},
            Decimal("-1.25"),
        ),
        (
            {"TruncArith": "IntDiv"},
            "i",
            "x",
            "trunc_int_div",
            {"Decimal": [38, 0]},
            Decimal(0),
        ),
        ({"TruncArith": "Rem"}, "a", "i", "trunc_rem", "Int16", -1),
        ({"TruncArith": "IntDiv"}, "a", "i", "trunc_int_div", "Int16", -2),
    ],
)
def test_original_arithmetic_functions(
    shadow_report, variant, left, right, operation, metadata, value
):
    expr = arithmetic_expr(variant, left, right)
    q = pl.LazyFrame(
        {"x": [Decimal("-5.25")], "y": [Decimal("0.5")], "a": [-5], "i": [2]},
        schema={
            "x": pl.Decimal(4, 2),
            "y": pl.Decimal(3, 1),
            "a": pl.Int16,
            "i": pl.Int16,
        },
    ).select(out=expr)
    assert q.collect()["out"].item() == value
    (r,) = shadow_report()["records"]
    assert r["operation"] == operation
    assert r["oracle"] == r["planned"] == r["actual"] == metadata
    if "DecimalArith" in variant:
        assert r["parameters"]["scale"] == metadata["Decimal"][1]


def test_log_dynamic_float_base_stays_opaque(shadow_report):
    q = pl.LazyFrame({"x": [4.0]}, schema={"x": pl.Float32}).select(
        out=pl.col("x").log(2.0)
    )
    assert q.collect()["out"].item() == 2.0
    (r,) = shadow_report()["records"]
    assert r["operation"] == "log"
    assert r["diagnostic_kind"] == "Unsupported"
    assert r["oracle"] is None
    assert r["planned"] == r["actual"] == "Float32"


def test_sign_rejects_string_at_schema_boundary(shadow_report):
    q = pl.LazyFrame({"x": ["1"]}).select(out=pl.col("x").sign())
    with pytest.raises(pl.exceptions.InvalidOperationError, match="sign"):
        q.collect_schema()
    (r,) = shadow_report()["schema_records"]
    assert r["operation"] == "sign"
    assert r["diagnostic_kind"] == "Invalid"
    assert r["diagnostic"] == "operand[0]: expected a numeric operand"
    assert r["oracle"] is r["planned"] is r["actual"] is None
