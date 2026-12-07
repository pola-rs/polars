from datetime import date
from decimal import Decimal

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def _assert_witness(
    shadow_report,
    lf,
    expr,
    variant,
    operation,
    dtype,
    metadata,
    values,
    *,
    ordered=True,
):
    q = lf.select(witness=expr)
    assert q.collect_schema() == {"witness": dtype}
    out = q.collect()["witness"]
    assert out.dtype == dtype
    result = out.to_list()
    if not ordered:
        result = sorted(result)
    assert result == values

    report = shadow_report()
    (schema,) = report["schema_records"]
    (returned,) = report["records"]
    for r in (schema, returned):
        assert r["operation"] == operation
        assert r["source_path"] == f"Expr.Function.{variant}"
        assert r["family"] == "order_stats"
        assert r["scope"] == "select"
        assert r["output"] == "witness"
        assert r["aliases"] == ["witness"]
        assert r["diagnostic_kind"] is None
        assert r["oracle"] == r["planned"] == metadata
        assert r["plan_matches"] is True
    assert returned["actual"] == metadata
    assert returned["actual_matches"] is True


@pytest.mark.parametrize(
    ("expr", "variant", "operation", "input_dtype", "input_values", "expected"),
    [
        pytest.param(
            pl.col("x").approx_n_unique(),
            "ApproxNUnique",
            "approx_n_unique",
            pl.UInt32,
            [7, 7, 7],
            [1],
            id="one-distinct-value",
        ),
        pytest.param(
            pl.col("x").arg_max(),
            "ArgMax",
            "arg_max",
            pl.Date,
            [date(1970, 1, 2), None, date(1970, 1, 3)],
            [2],
            id="argmax-date",
        ),
        pytest.param(
            pl.col("x").arg_max(),
            "ArgMax",
            "arg_max",
            pl.Int16,
            [None],
            [None],
            id="argmax-no-candidate",
        ),
        pytest.param(
            pl.col("x").arg_sort(descending=True, nulls_last=True),
            "ArgSort",
            "arg_sort",
            pl.Int16,
            [3, None, -2, 7],
            [3, 0, 2, 1],
            id="argsort-descending-null-last",
        ),
        pytest.param(
            pl.arg_where(pl.col("x")),
            "ArgWhere",
            "arg_where",
            pl.Boolean,
            [False, True, None, True],
            [1, 3],
            id="argwhere-valid-bool-mask",
        ),
        pytest.param(
            pl.arg_where(pl.col("x")),
            "ArgWhere",
            "arg_where",
            pl.Boolean,
            [False, None],
            [],
            id="argwhere-no-matches",
        ),
    ],
)
def test_missing_index_witnesses(
    shadow_report, expr, variant, operation, input_dtype, input_values, expected
):
    dtype = pl.get_index_type()
    _assert_witness(
        shadow_report,
        pl.LazyFrame({"x": input_values}, schema={"x": input_dtype}),
        expr,
        variant,
        operation,
        dtype,
        {pl.UInt32: "UInt32", pl.UInt64: "UInt64"}[dtype],
        expected,
    )


@pytest.mark.parametrize(
    ("expr", "variant", "operation", "input_dtype", "input_values", "expected"),
    [
        (
            pl.col("x").kurtosis(fisher=True, bias=True),
            "Kurtosis",
            "kurtosis",
            pl.Float32,
            [-1.0, -1.0, 1.0, 1.0],
            -2.0,
        ),
        (
            pl.col("x").skew(bias=False),
            "Skew",
            "skew",
            pl.Decimal(4, 1),
            [Decimal("-1.0"), Decimal("0.0"), Decimal("1.0")],
            0.0,
        ),
    ],
)
def test_missing_moment_witnesses(
    shadow_report, expr, variant, operation, input_dtype, input_values, expected
):
    _assert_witness(
        shadow_report,
        pl.LazyFrame({"x": input_values}, schema={"x": input_dtype}),
        expr,
        variant,
        operation,
        pl.Float64,
        "Float64",
        pytest.approx([expected]),
    )


def test_min_by_retains_logical_value_dtype_not_key_dtype(shadow_report):
    _assert_witness(
        shadow_report,
        pl.LazyFrame(
            {
                "x": [date(1970, 1, 1), date(1970, 1, 2), date(1970, 1, 3)],
                "k": [None, 3, -2],
            },
            schema={"x": pl.Date, "k": pl.Int16},
        ),
        pl.col("x").min_by("k"),
        "MinBy",
        "min_by",
        pl.Date,
        "Date",
        [date(1970, 1, 3)],
    )


def test_mode_retains_frozen_label_domain(shadow_report):
    dtype = pl.Enum(["high", "low"])
    _assert_witness(
        shadow_report,
        pl.LazyFrame({"x": ["low", "high", "low", None]}, schema={"x": dtype}),
        pl.col("x").mode(maintain_order=True),
        "Mode",
        "mode",
        dtype,
        {"Enum": ["high", "low"]},
        ["low"],
    )


def test_top_k_retains_input_width_without_promising_output_order(shadow_report):
    _assert_witness(
        shadow_report,
        pl.LazyFrame({"x": [1, 9, 3, 7]}, schema={"x": pl.UInt8}),
        pl.col("x").top_k(2),
        "TopK",
        "top_k",
        pl.UInt8,
        "UInt8",
        [7, 9],
        ordered=False,
    )
