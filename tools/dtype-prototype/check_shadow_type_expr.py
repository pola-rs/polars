import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def assert_cast(q, shadow_report, dtype, descriptor, target):
    assert q.collect_schema() == {"out": dtype}
    out = q.collect()["out"]
    assert out.dtype == dtype
    report = shadow_report()
    (schema,) = report["schema_records"]
    (execution,) = report["records"]
    for r in (schema, execution):
        assert r["operation"] == "cast"
        assert r["source_path"] == "Expr.Cast"
        assert r["parameters"]["target"] == target
        assert r["oracle"] == r["planned"] == descriptor
        assert r["diagnostic_kind"] is None
        assert r["plan_matches"] is True
    assert execution["actual"] == descriptor
    assert execution["actual_matches"] is True
    return out.to_list()


def test_static_literal_parameter_remains_dtype_descriptor(shadow_report):
    q = pl.LazyFrame({"x": [2]}, schema={"x": pl.Int8}).select(
        out=pl.col("x").cast(pl.Int16)
    )
    assert assert_cast(q, shadow_report, pl.Int16, "Int16", "Int16") == [2]


def test_dtype_of_column_is_bound_to_original_schema(shadow_report):
    q = pl.LazyFrame({"x": ["3", "7"], "ref": [1, 2]}).select(
        out=pl.col("x").cast(pl.dtype_of("ref"))
    )
    assert assert_cast(
        q, shadow_report, pl.Int64, "Int64", {"OfExpr": {"column": "ref"}}
    ) == [3, 7]


def test_dtype_of_aggregate_uses_independent_child_rule(shadow_report):
    q = pl.LazyFrame(
        {"x": ["3"], "ref": [1]}, schema={"x": pl.String, "ref": pl.Int16}
    ).select(out=pl.col("x").cast(pl.dtype_of(pl.col("ref").sum())))
    original = {
        "OfExpr": {
            "Agg": {
                "operation": "agg.sum",
                "parameters": {},
                "input": {"column": "ref"},
            }
        }
    }
    assert assert_cast(q, shadow_report, pl.Int64, "Int64", original) == [3]


def test_dtype_of_field_expression_uses_original_receiver_metadata(shadow_report):
    q = pl.LazyFrame(
        {"x": [3], "s": [{"value": 2}]},
        schema={"x": pl.Int8, "s": pl.Struct({"value": pl.Int16})},
    ).select(out=pl.col("x").cast(pl.dtype_of(pl.col("s").struct.field("value"))))
    original = {"OfExpr": {"StructField": {"name": "value", "input": {"column": "s"}}}}
    assert assert_cast(q, shadow_report, pl.Int16, "Int16", original) == [3]


@pytest.mark.parametrize(
    ("expr_type", "validation", "ref_type"),
    [
        (pl.dtype_of("ref").inner_dtype(), None, pl.List(pl.Int16)),
        (pl.dtype_of("ref").list.inner_dtype(), "list", pl.List(pl.Int16)),
        (pl.dtype_of("ref").arr.inner_dtype(), "array", pl.Array(pl.Int16, 2)),
    ],
)
def test_inner_projection_reuses_input_element_dtype(
    shadow_report, expr_type, validation, ref_type
):
    q = pl.LazyFrame(
        {"x": [3], "ref": [[1, 2]]}, schema={"x": pl.Int8, "ref": ref_type}
    ).select(out=pl.col("x").cast(expr_type))
    original = {
        "InnerDataType": {
            "input": {"OfExpr": {"column": "ref"}},
            "validation": validation,
        },
    }
    assert assert_cast(q, shadow_report, pl.Int16, "Int16", original) == [3]


@pytest.mark.parametrize(
    ("expr_type", "source", "dtype", "desc", "original"),
    [
        (
            pl.dtype_of("ref").wrap_in_list(),
            pl.List(pl.Int8),
            pl.List(pl.Int16),
            "List(Int16)",
            {"WrapInList": {"OfExpr": {"column": "ref"}}},
        ),
        (
            pl.dtype_of("ref").wrap_in_array(width=2),
            pl.Array(pl.Int8, 2),
            pl.Array(pl.Int16, 2),
            {"Array": ["Int16", 2]},
            {"WrapInArray": {"input": {"OfExpr": {"column": "ref"}}, "width": 2}},
        ),
    ],
)
def test_wrapped_target_preserves_shape_and_original_constructor(
    shadow_report, expr_type, source, dtype, desc, original
):
    q = pl.LazyFrame(
        {"x": [[1, 2]], "ref": [3]}, schema={"x": source, "ref": pl.Int16}
    ).select(out=pl.col("x").cast(expr_type))
    assert assert_cast(q, shadow_report, dtype, desc, original) == [[1, 2]]


@pytest.mark.parametrize(
    ("field", "selector"), [("value", {"name": "value"}), (-1, {"index": -1})]
)
def test_struct_dtype_projection_by_name_or_negative_index(
    shadow_report, field, selector
):
    q = pl.LazyFrame(
        {"x": [3], "s": [{"flag": False, "value": 7}]},
        schema={"x": pl.Int8, "s": pl.Struct({"flag": pl.Boolean, "value": pl.Int16})},
    ).select(out=pl.col("x").cast(pl.dtype_of("s").struct[field]))
    original = {"Struct": {"input": {"OfExpr": {"column": "s"}}, "field": selector}}
    assert assert_cast(q, shadow_report, pl.Int16, "Int16", original) == [3]


def test_struct_target_constructor_keeps_order_and_typed_reference(shadow_report):
    lf = pl.LazyFrame(
        {"x": [{"a": 1, "b": 2}], "r": [5]},
        schema={"x": pl.Struct({"a": pl.Int8, "b": pl.Int8}), "r": pl.Int16},
    )
    q = lf.select(
        out=pl.col("x").cast(
            pl.struct_with_fields({"a": pl.dtype_of("r"), "b": pl.Int32})
        )
    )
    assert assert_cast(
        q,
        shadow_report,
        pl.Struct({"a": pl.Int16, "b": pl.Int32}),
        {"Struct": [["a", "Int16"], ["b", "Int32"]]},
        {"StructWithFields": [["a", {"OfExpr": {"column": "r"}}], ["b", "Int32"]]},
    ) == [{"a": 1, "b": 2}]


def test_signedness_target_is_not_materialized_before_recording(shadow_report):
    q = pl.LazyFrame(
        {"x": [3], "ref": [1]}, schema={"x": pl.Int8, "ref": pl.Int16}
    ).select(out=pl.col("x").cast(pl.dtype_of("ref").to_unsigned_integer()))
    original = {"Int": {"input": {"OfExpr": {"column": "ref"}}, "op": "ToUnsigned"}}
    assert assert_cast(q, shadow_report, pl.UInt16, "UInt16", original) == [3]


@pytest.mark.parametrize(
    ("target", "descriptor"),
    [
        (pl.self_dtype(), "SelfDtype"),
        (
            pl.dtype_of("ref").list.inner_dtype(),
            {
                "InnerDataType": {
                    "input": {"OfExpr": {"column": "ref"}},
                    "validation": "list",
                }
            },
        ),
    ],
)
def test_unbound_self_and_wrong_container_are_invalid_targets(
    shadow_report, target, descriptor
):
    q = pl.LazyFrame({"x": [3], "ref": [1]}).select(out=pl.col("x").cast(target))
    with pytest.raises(pl.exceptions.PolarsError):
        q.collect_schema()
    (r,) = shadow_report()["schema_records"]
    assert r["source_path"] == "Expr.Cast"
    assert r["parameters"]["target"] == descriptor
    assert r["diagnostic_kind"] == "Invalid" and r["oracle"] is None


def test_dtype_of_single_expanded_selector_still_unresolved(shadow_report):
    q = pl.LazyFrame({"x": [3]}).select(out=pl.col("x").cast(pl.dtype_of(pl.all())))
    assert q.collect_schema() == {"out": pl.Int64}
    assert q.collect()["out"].to_list() == [3]
    (r,) = shadow_report()["records"]
    assert r["parameters"]["target"] == {
        "OfExpr": {"unavailable": "selector expansion"}
    }
    assert r["diagnostic_kind"] == "Unsupported" and r["oracle"] is None


def test_dtype_of_callback_does_not_use_its_declared_output(shadow_report):
    calls = []

    def opaque(s):
        calls.append(True)
        return s

    lf = pl.LazyFrame({"x": [3], "ref": [2]}, schema={"x": pl.Int8, "ref": pl.Int16})
    target = pl.dtype_of(pl.col("ref").map_batches(opaque, return_dtype=pl.Int16))
    q = lf.select(out=pl.col("x").cast(target))
    assert q.collect_schema() == {"out": pl.Int16}
    assert not calls
    (r,) = shadow_report()["schema_records"]
    assert r["parameters"]["target"] == {
        "OfExpr": {"unavailable": "unsupported original expression"},
    }
    assert r["diagnostic_kind"] == "Unsupported" and r["oracle"] is None


def test_dtype_expression_depth_budget_stays_unresolved(shadow_report):
    target = pl.dtype_of("ref")
    dtype = pl.Int8
    value = 7
    for _ in range(10):
        target = target.wrap_in_list()
        dtype = pl.List(dtype)
        value = [value]
    q = pl.LazyFrame(
        {"x": [value], "ref": [1]}, schema={"x": dtype, "ref": pl.Int8}
    ).select(out=pl.col("x").cast(target))
    assert q.collect_schema() == {"out": dtype}
    (r,) = shadow_report()["schema_records"]
    assert r["diagnostic_kind"] == "Unsupported"
    assert r["oracle"] is None and r["planned"] is not None
