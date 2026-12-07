from datetime import UTC, datetime, time
from decimal import Decimal

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def assert_boolean_query(query, shadow_report, operation, values, parameters=None):
    assert query.collect_schema() == {"out": pl.Boolean}
    out = query.collect()["out"]
    assert out.dtype == pl.Boolean
    assert out.to_list() == values
    report = shadow_report()
    (schema,) = report["schema_records"]
    (execution,) = (r for r in report["records"] if r["output"] == "out")
    for record in (schema, execution):
        assert record["operation"] == operation
        assert record["family"] == "boolean"
        assert record["parameters"] == (parameters or {})
        assert record["diagnostic_kind"] is None
        assert record["oracle"] == record["planned"] == "Boolean"
        assert record["plan_matches"] is True
    assert execution["actual"] == "Boolean"
    assert execution["actual_matches"] is True


@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        ("is_nan", [True, False, False, None]),
        ("is_not_nan", [False, True, True, None]),
        ("is_finite", [False, False, True, None]),
        ("is_infinite", [False, True, False, None]),
    ],
)
def test_float_classification(shadow_report, operation, expected):
    lf = pl.LazyFrame({"x": [float("nan"), float("inf"), 1.0, None]})
    q = lf.select(out=getattr(pl.col("x"), operation)())
    assert_boolean_query(q, shadow_report, operation, expected)


@pytest.mark.parametrize(
    ("dtype", "values", "expected"),
    [(pl.Int16, [1, None], [True, None]), (pl.Null, [None, None], [None, None])],
)
def test_nonfloat_classification(shadow_report, dtype, values, expected):
    q = pl.LazyFrame({"x": values}, schema={"x": dtype}).select(
        out=pl.col("x").is_finite()
    )
    assert_boolean_query(q, shadow_report, "is_finite", expected)


@pytest.mark.parametrize(
    ("dtype", "value"),
    [
        (pl.Binary, b"x"),
        (pl.Enum(["x", "y"]), "x"),
        (pl.Categorical, "x"),
        (pl.Time, time(1)),
        (pl.Datetime("us", "UTC"), datetime(2026, 1, 1, tzinfo=UTC)),
        (pl.List(pl.Struct({"category": pl.Enum(["x"])})), [{"category": "x"}]),
    ],
)
def test_null_mask_accepts_concrete_metadata(shadow_report, dtype, value):
    q = pl.LazyFrame({"x": [value, None]}, schema={"x": dtype}).select(
        out=pl.col("x").is_null()
    )
    assert_boolean_query(q, shadow_report, "is_null", [False, True])


def test_grouped_boolean_reductions_and_rowwise_negative_control(shadow_report):
    q = (
        pl.LazyFrame(
            {"g": [1, 1], "b": [True, None], "s": [None, None], "x": [2, 1]},
            schema={"g": pl.Int64, "b": pl.Boolean, "s": pl.String, "x": pl.Int64},
        )
        .group_by("g")
        .agg(
            any_value=pl.col("b").any(ignore_nulls=False),
            all_values=pl.col("b").all(ignore_nulls=False),
            empty=pl.col("s").is_empty(ignore_nulls=True),
            has_null=pl.col("s").has_nulls(),
            sorted=pl.col("x").is_sorted(descending=None, nulls_last=True),
            mask=pl.col("b").is_not_null(),
        )
    )
    assert q.collect_schema() == {
        "g": pl.Int64,
        "any_value": pl.Boolean,
        "all_values": pl.Boolean,
        "empty": pl.Boolean,
        "has_null": pl.Boolean,
        "sorted": pl.Boolean,
        "mask": pl.List(pl.Boolean),
    }
    assert q.collect().to_dict(as_series=False) == {
        "g": [1],
        "any_value": [True],
        "all_values": [None],
        "empty": [True],
        "has_null": [True],
        "sorted": [True],
        "mask": [[True, False]],
    }
    expected = [
        ("any_value", "any", {"ignore_nulls": False}),
        ("all_values", "all", {"ignore_nulls": False}),
        ("empty", "is_empty_ignore_nulls", {"ignore_nulls": True}),
        ("has_null", "has_nulls", {}),
        ("sorted", "is_sorted", {"descending": None, "nulls_last": True}),
    ]
    report = shadow_report()
    for records in (report["schema_records"], report["records"]):
        *records, mask = records
        assert mask["output"] == "mask" and mask["comparison"] == "group_output"
        assert mask["group_output_oracle"] == {"List": "Boolean"}
        assert [
            (r["output"], r["operation"], r["parameters"]) for r in records
        ] == expected
        for r in records:
            assert r["scope"] == "group_by"
            assert r["oracle"] == r["planned"] == "Boolean"
            assert r["plan_matches"] is True
    assert all(r["actual_matches"] is True for r in report["records"])


def test_nested_boolean_child_is_independently_resolved(shadow_report):
    q = pl.LazyFrame({"x": [b"x", None]}).select(out=pl.col("x").is_not_null().not_())
    assert_boolean_query(q, shadow_report, "not", [False, True])
    (record,) = shadow_report()["records"]
    (child,) = record["inputs"]
    assert child["operation"] == "is_not_null"
    assert child["oracle"] == "Boolean"


def test_not_preserves_integer_width(shadow_report):
    q = pl.LazyFrame({"x": [1, 255, None]}, schema={"x": pl.UInt8}).select(
        out=pl.col("x").not_()
    )
    assert q.collect_schema() == {"out": pl.UInt8}
    out = q.collect()["out"]
    assert out.dtype == pl.UInt8 and out.to_list() == [254, 0, None]
    (record,) = shadow_report()["records"]
    assert record["operation"] == "not"
    assert record["oracle"] == record["planned"] == record["actual"] == "UInt8"
    assert record["plan_matches"] is record["actual_matches"] is True


@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        ("is_first_distinct", [True, False, True, True, False]),
        ("is_last_distinct", [False, True, True, False, True]),
        ("is_unique", [False, False, True, False, False]),
        ("is_duplicated", [True, True, False, True, True]),
    ],
)
def test_distinct_masks(shadow_report, operation, expected):
    lf = pl.LazyFrame({"x": [[1], [1], [2], None, None]})
    q = lf.select(out=getattr(pl.col("x"), operation)())
    assert_boolean_query(q, shadow_report, operation, expected)


def test_sortedness_of_lists(shadow_report):
    q = pl.LazyFrame({"x": [[1, 5], [2], None]}).select(
        out=pl.col("x").is_sorted(descending=False, nulls_last=True)
    )
    assert_boolean_query(
        q, shadow_report, "is_sorted", [True], {"descending": False, "nulls_last": True}
    )


@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        ("all_horizontal", [False, None, False]),
        ("any_horizontal", [True, True, None]),
    ],
)
def test_horizontal_truth_conversion(shadow_report, operation, expected):
    q = pl.LazyFrame({"x": [0, 3, None], "y": [True, None, False]}).select(
        out=getattr(pl, operation)("x", "y")
    )
    assert_boolean_query(q, shadow_report, operation, expected)


def test_between_with_original_integer_literals(shadow_report):
    q = pl.LazyFrame({"x": [-1, 0, 2, None]}, schema={"x": pl.Int16}).select(
        out=pl.col("x").is_between(-1, 2, closed="left")
    )
    assert_boolean_query(
        q, shadow_report, "is_between", [True, True, False, None], {"closed": "left"}
    )
    (record,) = shadow_report()["records"]
    assert record["inputs"][1:] == [{"int": "-1"}, {"int": "2"}]


def test_between_in_an_ordered_temporal_domain(shadow_report):
    q = pl.LazyFrame({"x": [time(0), time(2), time(3)]}).select(
        out=pl.col("x").is_between(time(1), time(3))
    )
    assert_boolean_query(
        q, shadow_report, "is_between", [False, True, True], {"closed": "both"}
    )


@pytest.mark.parametrize("haystack", [pl.List(pl.UInt8), pl.Array(pl.UInt8, 2)])
def test_membership_is_exact(shadow_report, haystack):
    q = pl.LazyFrame(
        {"needle": [255, 256, None], "haystack": [[0, 255], [0, 255], [None, 0]]},
        schema={"needle": pl.Int64, "haystack": haystack},
    ).select(out=pl.col("needle").is_in("haystack", nulls_equal=True))
    assert_boolean_query(
        q, shadow_report, "is_in", [True, False, True], {"nulls_equal": True}
    )


def test_close_with_numeric_coercion(shadow_report):
    q = pl.LazyFrame({"x": [1, 2, None], "y": [1.25, 2.5, 0.0]}).select(
        out=pl.col("x").is_close("y", abs_tol=0.25, rel_tol=0, nans_equal=True)
    )
    assert_boolean_query(
        q,
        shadow_report,
        "is_close",
        [True, False, None],
        {"abs_tol": 0.25, "rel_tol": 0.0, "nans_equal": True},
    )


@pytest.mark.parametrize(
    ("operation", "expr", "values"),
    [
        ("is_nan", pl.col("x").is_nan(), {"x": [Decimal("1.2")]}),
        ("not", pl.col("x").not_(), {"x": [1.0]}),
        ("any_horizontal", pl.any_horizontal("x", "y"), {"x": [False], "y": ["yes"]}),
        ("is_between", pl.col("x").is_between("y", "y"), {"x": [[1]], "y": [[2]]}),
        ("is_in", pl.col("x").is_in("y"), {"x": [1], "y": [[1.0]]}),
        ("is_close", pl.col("x").is_close("y"), {"x": ["x"], "y": ["x"]}),
    ],
)
def test_boolean_invalid_dtype_domains(shadow_report, operation, expr, values):
    q = pl.LazyFrame(values).select(out=expr)
    with pytest.raises(pl.exceptions.PolarsError):
        q.collect()
    (record,) = shadow_report()["records"]
    assert record["operation"] == operation
    assert record["diagnostic_kind"] == "Invalid"
    assert record["oracle"] is record["actual"] is None
    assert record["error"] is not None


@pytest.mark.parametrize("dtype", [pl.Int64, pl.Float64, pl.Decimal(5, 1)])
def test_vertical_truth_conversion(shadow_report, dtype):
    q = pl.LazyFrame({"x": [0, 1]}, schema={"x": dtype}).select(
        pl.col("x").all().alias("all"), pl.col("x").any().alias("any")
    )
    assert q.collect().row(0) == (False, True)
    records = shadow_report()["records"]
    assert len(records) == 2
    assert all(r["oracle"] == "Boolean" and r["actual_matches"] for r in records)


def test_all_null_string_does_not_make_truth_conversion_legal(shadow_report):
    expr = pl.all_horizontal("s").alias("out")
    for value in [None, "yes"]:
        q = pl.LazyFrame({"s": [value]}, schema={"s": pl.String}).select(expr)
        if value is None:
            assert q.collect()["out"].to_list() == [None]
        else:
            with pytest.raises(pl.exceptions.InvalidOperationError):
                q.collect()
    empty, populated = shadow_report()["records"]
    assert empty["diagnostic_kind"] == populated["diagnostic_kind"] == "Invalid"
    assert empty["actual"] == "Boolean" and populated["actual"] is None


def test_between_with_incompatible_literal_bounds(shadow_report):
    with pytest.raises(pl.exceptions.ComputeError):
        pl.select(pl.lit(2).is_between(pl.lit("11"), pl.lit("33")))
    (r,) = shadow_report()["records"]
    assert r["operation"] == "is_between" and r["diagnostic_kind"] == "Invalid"
    assert r["inputs"] == [{"int": "2"}, {"typed": "String"}, {"typed": "String"}]
    assert r["phase"] == "planned" and r["planned"] == "Boolean" and r["actual"] is None
