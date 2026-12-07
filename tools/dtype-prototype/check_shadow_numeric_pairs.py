import io
import json

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def assert_numeric_pair(
    q, shadow_report, operation, source, dtype, descriptor, params=None
):
    assert q.collect_schema() == {"out": dtype}
    out = q.collect()["out"]
    assert out.dtype == dtype
    report = shadow_report()
    (schema,) = report["schema_records"]
    (execution,) = report["records"]
    for r in (schema, execution):
        assert r["operation"] == operation
        assert r["source_path"] == source
        assert r["parameters"] == (params or {})
        assert r["diagnostic_kind"] is None
        assert r["oracle"] == r["planned"] == descriptor
        assert r["plan_matches"] is True
    assert execution["actual"] == descriptor
    assert execution["actual_matches"] is True
    return out.to_list()


def rust_divide(lhs, rhs):
    # Python `/` constructs TrueDivide; deserialize the original Rust operator.
    serialized = json.loads((lhs / rhs).meta.serialize(format="json"))
    assert serialized["BinaryExpr"]["op"] == "TrueDivide"
    serialized["BinaryExpr"]["op"] = "RustDivide"
    return pl.Expr.deserialize(io.StringIO(json.dumps(serialized)), format="json")


A, B = pl.col("a"), pl.col("b")


@pytest.mark.parametrize(
    ("expr", "label", "variant", "expected"),
    [
        (A + B, "add", "Plus", [-5, 9, None]),
        (A - B, "sub", "Minus", [-9, 5, None]),
        (A * B, "*", "Multiply", [-14, 14, None]),
        (A // B, "//", "FloorDivide", [-4, 3, None]),
        (A.truncdiv(B), "trunc_div", "TruncDivide", [-3, 3, None]),
        (A % B, "%", "Modulus", [1, 1, None]),
        (rust_divide(A, B), "rust_div", "RustDivide", [-4, 3, None]),
    ],
)
def test_mixed_integer_arithmetic_keeps_exact_common_domain(
    shadow_report, expr, label, variant, expected
):
    q = pl.LazyFrame(
        {"a": [-7, 7, None], "b": [2, 2, 2]}, schema={"a": pl.Int8, "b": pl.UInt8}
    ).select(out=expr)
    values = assert_numeric_pair(
        q, shadow_report, label, f"Expr.BinaryExpr.{variant}", pl.Int16, "Int16"
    )
    assert values == expected


@pytest.mark.parametrize(
    ("expr", "label", "variant", "expected"),
    [
        (A == B, "eq", "Eq", [False, True, None]),
        (A.eq_missing(B), "==v", "EqValidity", [False, True, False]),
        (A != B, "!=", "NotEq", [True, False, None]),
        (A.ne_missing(B), "!=v", "NotEqValidity", [True, False, True]),
        (A < B, "<", "Lt", [True, False, None]),
        (A <= B, "<=", "LtEq", [True, True, None]),
        (A > B, ">", "Gt", [False, False, None]),
        (A >= B, ">=", "GtEq", [False, True, None]),
    ],
)
def test_mixed_integer_comparisons_have_boolean_result(
    shadow_report, expr, label, variant, expected
):
    q = pl.LazyFrame(
        {"a": [-7, 2, None], "b": [2, 2, 2]}, schema={"a": pl.Int8, "b": pl.UInt8}
    ).select(out=expr)
    values = assert_numeric_pair(
        q, shadow_report, label, f"Expr.BinaryExpr.{variant}", pl.Boolean, "Boolean"
    )
    assert values == expected


@pytest.mark.parametrize("swapped", [False, True])
def test_signed_unsigned_promotion_retains_all_uint64_bits(shadow_report, swapped):
    expr = B + A if swapped else A + B
    q = pl.LazyFrame(
        {"a": [-1], "b": [2**64 - 1]}, schema={"a": pl.Int64, "b": pl.UInt64}
    ).select(out=expr)
    assert assert_numeric_pair(
        q, shadow_report, "add", "Expr.BinaryExpr.Plus", pl.Int128, "Int128"
    ) == [2**64 - 2]


@pytest.mark.parametrize(
    ("left", "right", "out", "descriptor"),
    [
        (pl.Float32, pl.Int16, pl.Float32, "Float32"),
        (pl.Int16, pl.Float32, pl.Float32, "Float32"),
        (pl.Float32, pl.Int32, pl.Float64, "Float64"),
        (pl.Float32, pl.Float64, pl.Float64, "Float64"),
    ],
)
def test_typed_float_mixtures(shadow_report, left, right, out, descriptor):
    q = pl.LazyFrame({"a": [1], "b": [2]}, schema={"a": left, "b": right}).select(
        out=A + B
    )
    assert assert_numeric_pair(
        q, shadow_report, "add", "Expr.BinaryExpr.Plus", out, descriptor
    ) == [3]


def test_approximate_true_division_retains_existing_typed_rule(shadow_report):
    q = pl.LazyFrame(
        {"a": [-7.0], "b": [2]}, schema={"a": pl.Float32, "b": pl.Int64}
    ).select(out=A / B)
    assert assert_numeric_pair(
        q, shadow_report, "truediv", "Expr.BinaryExpr.TrueDivide", pl.Float64, "Float64"
    ) == [-3.5]


@pytest.mark.parametrize(
    ("expr", "label", "variant", "expected"),
    [
        (A.truncdiv(B), "trunc_div", "TruncDivide", [-3.0]),
        (rust_divide(A, B), "rust_div", "RustDivide", [-3.5]),
    ],
)
def test_float_trunc_and_rust_division_differ(
    shadow_report, expr, label, variant, expected
):
    q = pl.LazyFrame(
        {"a": [-7.0], "b": [2]}, schema={"a": pl.Float32, "b": pl.Int16}
    ).select(out=expr)
    values = assert_numeric_pair(
        q, shadow_report, label, f"Expr.BinaryExpr.{variant}", pl.Float32, "Float32"
    )
    assert values == expected


def test_wide_integer_float_comparison_does_not_need_a_common_storage_dtype(
    shadow_report,
):
    q = pl.LazyFrame(
        {"a": [2**53 + 1], "b": [float(2**53)]}, schema={"a": pl.Int64, "b": pl.Float64}
    ).select(out=A == B)
    assert q.collect_schema() == {"out": pl.Boolean}
    (r,) = shadow_report()["schema_records"]
    assert r["source_path"] == "Expr.BinaryExpr.Eq"
    assert r["planned"] == "Boolean"
    assert r["oracle"] == "Boolean" and r["plan_matches"] is True


def test_typed_float_compares_exactly_with_narrow_integer(shadow_report):
    q = pl.LazyFrame(
        {"a": [65535, 65535], "b": [65535.5, 65535.0]},
        schema={"a": pl.UInt16, "b": pl.Float32},
    ).select(out=A < B)
    assert assert_numeric_pair(
        q, shadow_report, "<", "Expr.BinaryExpr.Lt", pl.Boolean, "Boolean"
    ) == [True, False]


@pytest.mark.parametrize("swapped", [False, True])
@pytest.mark.parametrize(
    ("method", "label", "variant", "expected", "params"),
    [
        ("cov", "cov", "Covariance", 2.0, {"ddof": 1}),
        ("pearson", "pearson_correlation", "Pearson", 1.0, {}),
        (
            "spearman",
            "spearman_rank_correlation",
            "SpearmanRank",
            1.0,
            {"propagate_nans": False},
        ),
    ],
)
def test_correlation_uses_both_float_widths(
    shadow_report, method, label, variant, expected, params, swapped
):
    lf = pl.LazyFrame(
        {"a": [1.0, 2.0, 3.0], "b": [2.0, 4.0, 6.0]},
        schema={"a": pl.Float32, "b": pl.Float64},
    )
    a, b = ("b", "a") if swapped else ("a", "b")
    expr = pl.cov(a, b) if method == "cov" else pl.corr(a, b, method=method)
    q = lf.select(out=expr)
    values = assert_numeric_pair(
        q,
        shadow_report,
        label,
        f"Expr.Function.Correlation.{variant}",
        pl.Float64,
        "Float64",
        params,
    )
    assert values == pytest.approx([expected])


@pytest.mark.parametrize("swapped", [False, True])
def test_integer_covariance_is_float64_in_both_orders(shadow_report, swapped):
    lf = pl.LazyFrame(
        {"a": [1, 2, 3], "b": [2, 4, 6]}, schema={"a": pl.Int32, "b": pl.UInt8}
    )
    a, b = ("b", "a") if swapped else ("a", "b")
    q = lf.select(out=pl.cov(a, b))
    values = assert_numeric_pair(
        q,
        shadow_report,
        "cov",
        "Expr.Function.Correlation.Covariance",
        pl.Float64,
        "Float64",
        {"ddof": 1},
    )
    assert values == pytest.approx([2.0])


@pytest.mark.parametrize("swapped", [False, True])
def test_non_numeric_covariance_is_invalid_in_both_orders(shadow_report, swapped):
    lf = pl.LazyFrame({"a": [1.0, 2.0], "b": ["3", "4"]})
    a, b = ("b", "a") if swapped else ("a", "b")
    # Native schema infers a float result without checking both original domains.
    assert lf.select(out=pl.cov(a, b)).collect_schema() == {"out": pl.Float64}
    (r,) = shadow_report()["schema_records"]
    assert r["source_path"] == "Expr.Function.Correlation.Covariance"
    assert r["diagnostic_kind"] == "Invalid" and r["oracle"] is None
    assert r["diagnostic"].startswith("operand[0]" if swapped else "operand[1]")
