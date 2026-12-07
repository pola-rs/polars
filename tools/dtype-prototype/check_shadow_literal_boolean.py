import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def assert_boolean_record(record, operation, variant, literal, params):
    assert record["operation"] == operation
    assert record["family"] == "boolean"
    assert record["source_path"] == f"Expr.Function.Boolean.{variant}"
    assert record["parameters"] == params
    assert record["inputs"] == [{"float": literal}]
    assert record["diagnostic_kind"] is None
    assert record["oracle"] == record["planned"] == "Boolean"
    assert record["plan_matches"] is True
    if record["source"] == "collect":
        assert record["actual"] == "Boolean"
        assert record["actual_matches"] is True


@pytest.mark.parametrize(
    ("expr", "operation", "variant", "literal", "params", "expected"),
    [
        (
            pl.lit(1.0000000000000002).is_null(),
            "is_null",
            "IsNull",
            "1.0000000000000002",
            {},
            False,
        ),
        (
            pl.lit(float("nan")).is_not_null(),
            "is_not_null",
            "IsNotNull",
            "NaN",
            {},
            True,
        ),
        (pl.lit(3.25).has_nulls(), "has_nulls", "HasNulls", "3.25", {}, False),
        (
            pl.lit(3.25).is_empty(),
            "is_empty",
            "IsEmpty",
            "3.25",
            {"ignore_nulls": False},
            False,
        ),
        (
            pl.lit(3.25).is_empty(ignore_nulls=True),
            "is_empty_ignore_nulls",
            "IsEmpty",
            "3.25",
            {"ignore_nulls": True},
            False,
        ),
    ],
)
def test_direct_original_float_has_width_invariant_boolean_dtype(
    shadow_report, expr, operation, variant, literal, params, expected
):
    q = pl.LazyFrame({"ignored": [1, 2]}).select(expr)
    assert q.collect_schema() == {"literal": pl.Boolean}
    out = q.collect()["literal"]
    assert out.dtype == pl.Boolean
    assert out.to_list() == [expected]
    report = shadow_report()
    for kind in ("schema_records", "records"):
        (r,) = report[kind]
        assert r["output"] == "literal"
        assert_boolean_record(r, operation, variant, literal, params)


def test_grouped_literal_boolean_scalar_roots(shadow_report):
    lf = pl.LazyFrame({"g": [1, 1, 2]})
    q = lf.group_by("g", maintain_order=True).agg(
        has=pl.lit(3.25).has_nulls(),
        empty=pl.lit(3.25).is_empty(ignore_nulls=True),
    )
    assert q.collect_schema() == {"g": pl.Int64, "has": pl.Boolean, "empty": pl.Boolean}
    assert q.collect().to_dict(as_series=False) == {
        "g": [1, 2],
        "has": [False, False],
        "empty": [False, False],
    }
    report = shadow_report()
    for kind in ("schema_records", "records"):
        has, empty = report[kind]
        assert has["scope"] == empty["scope"] == "group_by"
        assert_boolean_record(has, "has_nulls", "HasNulls", "3.25", {})
        assert_boolean_record(
            empty,
            "is_empty_ignore_nulls",
            "IsEmpty",
            "3.25",
            {"ignore_nulls": True},
        )


@pytest.mark.parametrize(
    ("expr", "path", "dtype", "value"),
    [
        (pl.lit(3.25).abs(), "Expr.Function.Abs", pl.Float64, 3.25),
        (pl.lit(1e40).is_finite(), "Expr.Function.Boolean.IsFinite", pl.Boolean, True),
    ],
)
def test_classification_needs_no_float_width_but_abs_does(
    shadow_report, expr, path, dtype, value
):
    q = pl.LazyFrame({"ignored": [1]}).select(out=expr)
    assert q.collect_schema() == {"out": dtype}
    assert q.collect()["out"].to_list() == [value]
    (r,) = shadow_report()["records"]
    assert r["source_path"] == path
    assert "float" in r["inputs"][0]
    if path == "Expr.Function.Abs":
        assert r["diagnostic_kind"] == "Unsupported" and r["oracle"] is None
    else:
        assert r["oracle"] == "Boolean" and r["actual_matches"] is True


def test_named_literal_argument_keeps_its_original_token(shadow_report):
    q = pl.LazyFrame({"ignored": [1]}).select(out=pl.lit(3.25).alias("arg").is_null())
    assert q.collect()["out"].to_list() == [False]
    (r,) = shadow_report()["records"]
    assert r["inputs"] == [{"float": "3.25", "aliases": ["arg"]}]
    assert r["oracle"] == "Boolean" and r["actual_matches"] is True


def test_nested_boolean_child_composes_without_assigning_float_dtype(shadow_report):
    q = pl.LazyFrame({"ignored": [1]}).select(out=pl.lit(3.25).is_null().not_())
    assert q.collect()["out"].to_list() == [True]
    (r,) = shadow_report()["records"]
    assert r["operation"] == "not"
    assert r["diagnostic_kind"] is None
    assert r["oracle"] == r["actual"] == "Boolean"
    assert r["actual_matches"] is True
    (child,) = r["inputs"]
    assert child["operation"] == "is_null"
    assert child["inputs"] == [{"float": "3.25"}]
    assert child["diagnostic_kind"] is None and child["oracle"] == "Boolean"


def test_boolean_scope_does_not_use_declared_udf_return_dtype(shadow_report):
    calls = []

    def opaque(s):
        calls.append(True)
        return s

    q = pl.LazyFrame({"x": [3.25]}).select(
        out=pl.col("x").map_batches(opaque, return_dtype=pl.Float64).is_null()
    )
    assert q.collect_schema() == {"out": pl.Boolean}
    assert not calls
    (r,) = shadow_report()["schema_records"]
    assert r["operation"] == "is_null"
    assert r["diagnostic_kind"] == "Unsupported" and r["oracle"] is None
