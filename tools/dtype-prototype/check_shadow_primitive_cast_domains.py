import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def assert_cast_record(record, descriptor, mode):
    assert record["operation"] == "cast"
    assert record["source_path"] == "Expr.Cast"
    assert record["parameters"] == {"target": descriptor, "options": mode}
    assert record["diagnostic_kind"] is None
    assert record["oracle"] == record["planned"] == descriptor
    assert record["plan_matches"] is True
    if record["phase"] == "returned":
        assert record["actual"] == descriptor
        assert record["actual_matches"] is True


def assert_cast_query(q, shadow_report, target, descriptor, mode):
    assert q.collect_schema() == {"out": target}
    out = q.collect()["out"]
    assert out.dtype == target
    report = shadow_report()
    (schema,) = report["schema_records"]
    (result,) = report["records"]
    assert_cast_record(schema, descriptor, mode)
    assert_cast_record(result, descriptor, mode)
    return out.to_list()


@pytest.mark.parametrize(
    ("source", "target", "descriptor", "value", "expected"),
    [
        (pl.UInt8, pl.Float32, "Float32", 255, 255.0),
        (pl.Int32, pl.Float32, "Float32", -(2**24 + 1), -float(2**24)),
        (pl.UInt32, pl.Float32, "Float32", 2**24 + 1, float(2**24)),
        (pl.Int64, pl.Float32, "Float32", 2**24 + 1, float(2**24)),
        (pl.Int64, pl.Float64, "Float64", 2**53 + 1, float(2**53)),
        (pl.UInt64, pl.Float64, "Float64", 2**64 - 1, float(2**64)),
    ],
)
def test_strict_integer_to_float_can_round(
    shadow_report, source, target, descriptor, value, expected
):
    q = pl.LazyFrame({"x": [value, None]}, schema={"x": source}).select(
        out=pl.col("x").cast(target)
    )
    assert assert_cast_query(q, shadow_report, target, descriptor, "strict") == [
        expected,
        None,
    ]


@pytest.mark.parametrize(
    ("kwargs", "mode"),
    [
        ({"strict": False}, "non_strict"),
        ({"wrap_numerical": True}, "overflowing"),
    ],
)
def test_integer_to_float_modes_do_not_change_rounding(shadow_report, kwargs, mode):
    q = pl.LazyFrame({"x": [2**24 + 1]}, schema={"x": pl.Int32}).select(
        out=pl.col("x").cast(pl.Float32, **kwargs)
    )
    assert assert_cast_query(q, shadow_report, pl.Float32, "Float32", mode) == [
        float(2**24)
    ]


@pytest.mark.parametrize(
    ("source", "target", "descriptor"),
    [
        (pl.Float16, pl.Float32, "Float32"),
        (pl.Float16, pl.Float64, "Float64"),
        (pl.Float32, pl.Float16, "Float16"),
        (pl.Float32, pl.Float64, "Float64"),
        (pl.Float64, pl.Float16, "Float16"),
        (pl.Float64, pl.Float32, "Float32"),
    ],
)
def test_all_float_representations_have_width_change_routes(
    shadow_report, source, target, descriptor
):
    q = pl.LazyFrame({"x": [1.5, -2.25, None]}, schema={"x": source}).select(
        out=pl.col("x").cast(target)
    )
    assert assert_cast_query(q, shadow_report, target, descriptor, "strict") == [
        1.5,
        -2.25,
        None,
    ]


@pytest.mark.parametrize(
    ("kwargs", "mode"),
    [
        ({}, "strict"),
        ({"strict": False}, "non_strict"),
        ({"wrap_numerical": True}, "overflowing"),
    ],
)
def test_float_width_change_can_produce_infinity_without_null(
    shadow_report, kwargs, mode
):
    q = pl.LazyFrame({"x": [float(2**24 + 1), 1e40, None]}).select(
        out=pl.col("x").cast(pl.Float32, **kwargs)
    )
    assert assert_cast_query(q, shadow_report, pl.Float32, "Float32", mode) == [
        float(2**24),
        float("inf"),
        None,
    ]


@pytest.mark.parametrize(
    ("source", "target", "descriptor", "values", "expected"),
    [
        (pl.Float16, pl.Int16, "Int16", [3.5, -3.5, None], [3, -3, None]),
        (pl.Float32, pl.UInt8, "UInt8", [255.75, -0.75, None], [255, 0, None]),
        (pl.Float64, pl.Int8, "Int8", [127.75, -128.75, None], [127, -128, None]),
    ],
)
def test_strict_float_to_integer_truncates_if_integral_part_fits(
    shadow_report, source, target, descriptor, values, expected
):
    q = pl.LazyFrame({"x": values}, schema={"x": source}).select(
        out=pl.col("x").cast(target)
    )
    assert assert_cast_query(q, shadow_report, target, descriptor, "strict") == expected


def test_strict_float_to_integer_overflow_is_a_value_failure(shadow_report):
    q = pl.LazyFrame({"x": [127.75, 128.0, -129.0]}).select(
        out=pl.col("x").cast(pl.Int8)
    )
    assert q.collect_schema() == {"out": pl.Int8}
    with pytest.raises(pl.exceptions.InvalidOperationError, match="conversion"):
        q.collect()
    report = shadow_report()
    (schema,) = report["schema_records"]
    (failed,) = report["records"]
    for r in (schema, failed):
        assert_cast_record(r, "Int8", "strict")
    assert failed["phase"] == "planned"
    assert failed["actual"] is None


def test_non_strict_float_to_integer_only_nulls_unrepresentable_rows(shadow_report):
    q = pl.LazyFrame(
        {"x": [127.75, -128.75, 128.0, -129.0, float("inf"), float("nan"), None]}
    ).select(out=pl.col("x").cast(pl.Int8, strict=False))
    assert assert_cast_query(q, shadow_report, pl.Int8, "Int8", "non_strict") == [
        127,
        -128,
        None,
        None,
        None,
        None,
        None,
    ]


def test_non_strict_float_to_uint64_at_upper_boundary(shadow_report):
    below_limit = 2**64 - 2**11
    q = pl.LazyFrame({"x": [float(below_limit), float(2**64), -1.0]}).select(
        out=pl.col("x").cast(pl.UInt64, strict=False)
    )
    assert assert_cast_query(q, shadow_report, pl.UInt64, "UInt64", "non_strict") == [
        below_limit,
        None,
        None,
    ]


def test_overflowing_float_to_integer_keeps_policy_gap(shadow_report):
    q = pl.LazyFrame({"x": [256.0]}).select(
        out=pl.col("x").cast(pl.UInt8, wrap_numerical=True)
    )
    assert q.collect_schema() == {"out": pl.UInt8}
    (r,) = shadow_report()["schema_records"]
    assert r["parameters"] == {"target": "UInt8", "options": "overflowing"}
    assert r["diagnostic_kind"] == "Unsupported"
    assert r["oracle"] is None


def test_primitive_leaf_does_not_bypass_strict_struct_names(shadow_report):
    source = pl.Struct({"a": pl.UInt8, "b": pl.Int16})
    target = pl.Struct({"b": pl.Float32, "a": pl.Float32})
    lf = pl.LazyFrame({"x": [{"a": 1, "b": 2}]}, schema={"x": source})
    strict = lf.select(out=pl.col("x").cast(target))
    non_strict = lf.select(out=pl.col("x").cast(target, strict=False))
    with pytest.raises(pl.exceptions.InvalidOperationError):
        strict.collect()
    assert non_strict.collect()["out"].to_list() == [{"b": 2.0, "a": 1.0}]
    rejected, returned = shadow_report()["records"]
    assert rejected["diagnostic_kind"] == "Invalid"
    assert rejected["oracle"] is None
    assert_cast_record(
        returned, {"Struct": [["b", "Float32"], ["a", "Float32"]]}, "non_strict"
    )
