from datetime import date
from decimal import Decimal

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def assert_bitwise_records(report, expected, scope="select"):
    for source, records in (
        ("schema", report["schema_records"]),
        ("collect", report["records"]),
    ):
        assert [
            (r["output"], r["operation"], r["source_path"], r["oracle"])
            for r in records
        ] == [
            (name, operation, f"Expr.Function.Bitwise.{variant}", dtype)
            for name, operation, variant, dtype in expected
        ]
        for r in records:
            assert r["scope"] == scope
            assert r["family"] == "bitwise"
            assert r["parameters"] == {}
            assert r["diagnostic_kind"] is None
            assert r["planned"] == r["oracle"]
            assert r["plan_matches"] is True
            if source == "collect":
                assert r["actual"] == r["oracle"]
                assert r["actual_matches"] is True


def test_six_bit_counts_have_fixed_u32_output(shadow_report):
    lf = pl.LazyFrame({"x": [0b11010011, 0b00101100, None]}, schema={"x": pl.UInt8})
    cases = [
        ("count_ones", "CountOnes", [5, 3, None]),
        ("count_zeros", "CountZeros", [3, 5, None]),
        ("leading_ones", "LeadingOnes", [2, 0, None]),
        ("leading_zeros", "LeadingZeros", [0, 2, None]),
        ("trailing_ones", "TrailingOnes", [2, 0, None]),
        ("trailing_zeros", "TrailingZeros", [0, 2, None]),
    ]
    q = lf.select(
        **{name: getattr(pl.col("x"), f"bitwise_{name}")() for name, _, _ in cases}
    )
    assert q.collect_schema() == {name: pl.UInt32 for name, _, _ in cases}
    assert q.collect().to_dict(as_series=False) == {
        name: values for name, _, values in cases
    }
    assert_bitwise_records(
        shadow_report(), [(name, name, variant, "UInt32") for name, variant, _ in cases]
    )


@pytest.mark.parametrize(
    ("dtype", "values", "counts"),
    [
        (pl.Int8, [-2, 0, None], [7, 0, None]),
        (pl.UInt64, [2**64 - 1, 0, None], [64, 0, None]),
        (pl.Boolean, [True, False, None], [1, 0, None]),
    ],
)
def test_bit_counts_use_input_width_not_output_width(
    shadow_report, dtype, values, counts
):
    q = pl.LazyFrame({"x": values}, schema={"x": dtype}).select(
        out=pl.col("x").bitwise_count_ones()
    )
    assert q.collect_schema() == {"out": pl.UInt32}
    assert q.collect()["out"].to_list() == counts
    assert_bitwise_records(
        shadow_report(), [("out", "count_ones", "CountOnes", "UInt32")]
    )


@pytest.mark.parametrize(
    ("dtype", "label", "values", "expected"),
    [
        (pl.Int16, "Int16", [-2, 3, None], [2, -1, -3]),
        (pl.Boolean, "Boolean", [True, False, None], [False, True, True]),
        (pl.Int16, "Int16", [], [None, None, None]),
    ],
)
def test_bitwise_reductions_preserve_dtype(
    shadow_report, dtype, label, values, expected
):
    x = pl.col("x")
    q = pl.LazyFrame({"x": values}, schema={"x": dtype}).select(
        a=x.bitwise_and(), o=x.bitwise_or(), x=x.bitwise_xor()
    )
    assert q.collect_schema() == {"a": dtype, "o": dtype, "x": dtype}
    assert q.collect().row(0) == tuple(expected)
    assert_bitwise_records(
        shadow_report(),
        [
            ("a", "and", "And", label),
            ("o", "or", "Or", label),
            ("x", "xor", "Xor", label),
        ],
    )


def test_grouped_bitwise_reductions_exclude_rowwise_root(shadow_report):
    q = (
        pl.LazyFrame(
            {"g": [1, 1, 1], "x": [0x85, 0x84, None]},
            schema={"g": pl.Int64, "x": pl.UInt8},
        )
        .group_by("g")
        .agg(
            a=pl.col("x").bitwise_and(),
            o=pl.col("x").bitwise_or(),
            x=pl.col("x").bitwise_xor(),
            bits=pl.col("x").bitwise_count_ones(),
        )
    )
    assert q.collect_schema() == {
        "g": pl.Int64,
        "a": pl.UInt8,
        "o": pl.UInt8,
        "x": pl.UInt8,
        "bits": pl.List(pl.UInt32),
    }
    assert q.collect().to_dict(as_series=False) == {
        "g": [1],
        "a": [0x84],
        "o": [0x85],
        "x": [1],
        "bits": [[3, 2, None]],
    }
    assert_bitwise_records(
        shadow_report(),
        [
            ("a", "and", "And", "UInt8"),
            ("o", "or", "Or", "UInt8"),
            ("x", "xor", "Xor", "UInt8"),
        ],
        scope="group_by",
    )


def test_reduction_consumes_bit_count_dtype(shadow_report):
    q = pl.LazyFrame({"x": [0, 7, 129, None]}, schema={"x": pl.UInt8}).select(
        out=pl.col("x").bitwise_count_ones().bitwise_xor()
    )
    assert q.collect_schema() == {"out": pl.UInt32}
    assert q.collect()["out"].to_list() == [1]
    report = shadow_report()
    assert_bitwise_records(report, [("out", "xor", "Xor", "UInt32")])
    (child,) = report["records"][0]["inputs"]
    assert child["operation"] == "count_ones"
    assert child["oracle"] == "UInt32"
    assert "source_path" not in child


@pytest.mark.parametrize(
    ("value", "dtype", "label"),
    [(7, pl.Int32, "Int32"), (2**35, pl.Int64, "Int64")],
)
def test_original_integer_literal_materializes_without_column_context(
    shadow_report, value, dtype, label
):
    q = pl.LazyFrame({"unused": [1]}).select(out=pl.lit(value).bitwise_and())
    assert q.collect_schema() == {"out": dtype}
    assert q.collect()["out"].to_list() == [value]
    report = shadow_report()
    assert_bitwise_records(report, [("out", "and", "And", label)])
    assert report["records"][0]["inputs"] == [{"int": str(value)}]


@pytest.mark.parametrize(
    ("value", "dtype", "method", "variant"),
    [
        (1.0, pl.Float64, "count_ones", "CountOnes"),
        (1.0, pl.Float32, "xor", "Xor"),
        (Decimal("1.0"), pl.Decimal(3, 1), "and", "And"),
        (date(2026, 1, 1), pl.Date, "trailing_zeros", "TrailingZeros"),
        ("5", pl.String, "or", "Or"),
        ([5], pl.List(pl.Int64), "leading_zeros", "LeadingZeros"),
        (None, pl.Null, "xor", "Xor"),
    ],
)
def test_storage_dtype_does_not_make_input_bitwise_compatible(
    shadow_report, value, dtype, method, variant
):
    q = pl.LazyFrame({"x": [value]}, schema={"x": dtype}).select(
        out=getattr(pl.col("x"), f"bitwise_{method}")()
    )
    with pytest.raises(pl.exceptions.InvalidOperationError):
        q.collect_schema()
    (r,) = shadow_report()["schema_records"]
    assert r["operation"] == method
    assert r["source_path"] == f"Expr.Function.Bitwise.{variant}"
    assert r["diagnostic_kind"] == "Invalid"
    assert r["oracle"] is None
