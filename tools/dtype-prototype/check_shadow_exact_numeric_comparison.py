import math
import operator

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414

COMPARISONS = [
    ("Eq", operator.eq),
    ("NotEq", operator.ne),
    ("EqValidity", pl.Expr.eq_missing),
    ("NotEqValidity", pl.Expr.ne_missing),
    ("Lt", operator.lt),
    ("LtEq", operator.le),
    ("Gt", operator.gt),
    ("GtEq", operator.ge),
]


def exact_comparison(relation, fn, left, right):
    if left is None or right is None:
        if relation == "EqValidity":
            return left is None and right is None
        if relation == "NotEqValidity":
            return (left is None) != (right is None)
        return None

    left_nan = isinstance(left, float) and math.isnan(left)
    right_nan = isinstance(right, float) and math.isnan(right)
    if left_nan or right_nan:
        left, right = left_nan, right_nan
    if relation == "EqValidity":
        return left == right
    if relation == "NotEqValidity":
        return left != right
    # Python compares mixed int/float values without first rounding the int.
    return fn(left, right)


def compare(frame, shadow_report):
    exprs, paths = {}, {}
    for relation, fn in COMPARISONS:
        for side, left, right in (("if", "i", "f"), ("fi", "f", "i")):
            name = f"{side}_{relation}"
            exprs[name] = fn(pl.col(left), pl.col(right))
            paths[name] = f"Expr.BinaryExpr.{relation}"
    q = frame.lazy().select(**exprs)
    expected_schema = dict.fromkeys(exprs, pl.Boolean)
    assert q.collect_schema() == expected_schema
    out = q.collect()
    assert out.schema == expected_schema

    report = shadow_report()
    for lane, total in (("schema_records", "schemas"), ("records", "collects")):
        records = {r["output"]: r for r in report[lane] if r["query"] == report[total]}
        assert records.keys() == exprs.keys()
        for name, record in records.items():
            assert record["source_path"] == paths[name]
            assert record["diagnostic_kind"] is None
            assert record["oracle"] == record["planned"] == "Boolean"
            assert record["plan_matches"] is True
            if lane == "records":
                assert record["actual"] == "Boolean"
                assert record["actual_matches"] is True
    return out


@pytest.mark.parametrize(
    ("int_dtype", "float_dtype"),
    [
        (pl.Int64, pl.Float32),
        (pl.Int64, pl.Float64),
        (pl.UInt64, pl.Float64),
        (pl.Int128, pl.Float64),
        (pl.UInt128, pl.Float64),
    ],
)
def test_typed_numeric_comparisons_and_exact_rows(
    int_dtype, float_dtype, shadow_report
):
    ints = [2, 3, None, None, 17, 7, 5, 1]
    floats = [2.0, 2.5, None, 1.0, float("nan"), float("inf"), -float("inf"), None]
    frame = pl.DataFrame(
        {"i": ints, "f": floats}, schema={"i": int_dtype, "f": float_dtype}
    )
    out = compare(frame, shadow_report)
    expected = {}
    for relation, fn in COMPARISONS:
        for side, left, right in (("if", ints, floats), ("fi", floats, ints)):
            expected[f"{side}_{relation}"] = [
                exact_comparison(relation, fn, a, b)
                for a, b in zip(left, right, strict=True)
            ]
    assert out.to_dict(as_series=False) == expected


@pytest.mark.parametrize(
    ("dtype", "integer", "floating"),
    [
        (pl.Int64, 2**53 + 1, float(2**53)),
        (pl.UInt128, 2**128 - 1, float(2**128)),
    ],
)
def test_precision_witness_keeps_boolean_dtype(dtype, integer, floating, shadow_report):
    frame = pl.DataFrame(
        {"i": [integer], "f": [floating]}, schema={"i": dtype, "f": pl.Float64}
    )
    assert frame.row(0) == (integer, floating)
    out = compare(frame, shadow_report)
    expected = exact_comparison("Eq", operator.eq, integer, floating)
    assert not expected
    if out["if_Eq"].item() is True and out["fi_Eq"].item() is True:
        pytest.xfail(
            "integer/float equality rounded two distinct values to the same float"
        )
    assert out["if_Eq"].item() is expected and out["fi_Eq"].item() is expected


def test_comparison_does_not_admit_mixed_arithmetic(shadow_report):
    lf = pl.LazyFrame({"i": [7], "f": [2.5]}, schema={"i": pl.Int64, "f": pl.Float64})
    q = lf.select(out=pl.col("i") + pl.col("f"))
    assert q.collect_schema() == {"out": pl.Float64}
    report = shadow_report()
    (record,) = [r for r in report["schema_records"] if r["query"] == report["schemas"]]
    assert record["source_path"] == "Expr.BinaryExpr.Plus"
    assert record["diagnostic_kind"] == "Unsupported"
    assert record["oracle"] is None
