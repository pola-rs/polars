import io
import json
from collections import Counter

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def assert_witness(q, shadow_report, operation, source_path, dtype, descriptor, params):
    assert q.collect_schema() == {"out": dtype}
    out = q.collect()["out"]
    assert out.dtype == dtype
    report = shadow_report()
    (schema,) = report["schema_records"]
    (execution,) = report["records"]
    for r in (schema, execution):
        assert r["operation"] == operation
        assert r["source_path"] == source_path
        assert r["parameters"] == params
        assert r["diagnostic_kind"] is None
        assert r["oracle"] == r["planned"] == descriptor
        assert r["plan_matches"] is True
    assert execution["actual"] == descriptor
    assert execution["actual_matches"] is True
    return out.to_list()


def original_logical_expr(variant):
    # Python '&' makes the bitwise And node, not either original logical node.
    serialized = json.loads((pl.col("a") & pl.col("b")).meta.serialize(format="json"))
    assert serialized["BinaryExpr"]["op"] == "And"
    serialized["BinaryExpr"]["op"] = variant
    return pl.Expr.deserialize(io.StringIO(json.dumps(serialized)), format="json")


@pytest.mark.parametrize(
    ("variant", "operation", "expected"),
    [
        (
            "LogicalAnd",
            "logical_and",
            [False, False, False, False, True, None, False, None, None],
        ),
        (
            "LogicalOr",
            "logical_or",
            [False, True, None, True, True, True, None, True, None],
        ),
    ],
)
def test_original_logical_operator_kleene_table(
    shadow_report, variant, operation, expected
):
    q = pl.LazyFrame(
        {
            "a": [False, False, False, True, True, True, None, None, None],
            "b": [False, True, None, False, True, None, False, True, None],
        },
        schema={"a": pl.Boolean, "b": pl.Boolean},
    ).select(out=original_logical_expr(variant))
    values = assert_witness(
        q,
        shadow_report,
        operation,
        f"Expr.BinaryExpr.{variant}",
        pl.Boolean,
        "Boolean",
        {},
    )
    assert values == expected


@pytest.mark.parametrize(
    ("method", "variant", "expected"),
    [
        ("difference", "Difference", [[1], [], [], None]),
        ("intersection", "Intersection", [[2, 3], [4], [], None]),
        ("symmetric_difference", "SymmetricDifference", [[1, 5], [5], [], None]),
        ("union", "Union", [[1, 2, 3, 5], [4, 5], [], None]),
    ],
)
def test_original_list_set_variant_preserves_typed_lane(
    shadow_report, method, variant, expected
):
    dtype = pl.List(pl.Int64)
    lf = pl.LazyFrame(
        {
            "a": [[3, 1, 1, 2], [4, 4], [], None],
            "b": [[2, 3, 5, 5], [5, 4], [], [9]],
        },
        schema={"a": dtype, "b": dtype},
    )
    q = lf.select(out=getattr(pl.col("a").list, f"set_{method}")("b"))
    values = assert_witness(
        q,
        shadow_report,
        f"list.{method}",
        f"Expr.Function.ListExpr.SetOperation.{variant}",
        dtype,
        "List(Int64)",
        {"set_operation": method},
    )
    assert [None if row is None else Counter(row) for row in values] == [
        None if row is None else Counter(row) for row in expected
    ]


@pytest.mark.parametrize(
    ("inner", "ddof", "input_values", "dtype", "descriptor", "expected"),
    [
        (pl.Int16, 1, [[1, 3, 5], [7], None], pl.Float64, "Float64", [2.0, None, None]),
        (pl.Float32, 0, [[1, 3], [7], None], pl.Float32, "Float32", [1.0, 0.0, None]),
    ],
)
def test_original_list_std_with_typed_lanes(
    shadow_report, inner, ddof, input_values, dtype, descriptor, expected
):
    q = pl.LazyFrame({"x": input_values}, schema={"x": pl.List(inner)}).select(
        out=pl.col("x").list.std(ddof=ddof)
    )
    values = assert_witness(
        q,
        shadow_report,
        "list.std",
        "Expr.Function.ListExpr.Std",
        dtype,
        descriptor,
        {"ddof": ddof},
    )
    assert values == expected
