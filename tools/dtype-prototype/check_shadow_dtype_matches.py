import polars as pl
import polars.selectors as cs
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


@pytest.mark.parametrize(
    ("dtype", "selector", "target", "name", "expected"),
    [
        (pl.Int8, cs.integer(), "Int8", "Integer", True),
        (pl.UInt64, cs.signed_integer(), "UInt64", "SignedInteger", False),
        (pl.Int64, cs.unsigned_integer(), "Int64", "UnsignedInteger", False),
        (pl.UInt128, cs.unsigned_integer(), "UInt128", "UnsignedInteger", True),
        (pl.Float32, cs.float(), "Float32", "Float", True),
        (pl.Decimal(10, 2), cs.float(), {"Decimal": [10, 2]}, "Float", False),
        (pl.Decimal(10, 2), cs.numeric(), {"Decimal": [10, 2]}, "Numeric", True),
        (pl.Decimal(10, 2), cs.decimal(), {"Decimal": [10, 2]}, "Decimal", True),
        (pl.Boolean, cs.numeric(), "Boolean", "Numeric", False),
        (pl.List(pl.Int8), cs.numeric(), "List(Int8)", "Numeric", False),
        (pl.Date, cs.temporal(), "Date", "Temporal", True),
        (pl.Time, cs.temporal(), "Time", "Temporal", True),
        (pl.Int64, cs.temporal(), "Int64", "Temporal", False),
        (
            pl.Datetime("ns", "Asia/Tokyo"),
            cs.datetime(),
            {"Datetime": ["ns", "Asia/Tokyo"]},
            "Datetime",
            True,
        ),
        (
            pl.Datetime("ms"),
            cs.datetime(),
            {"Datetime": ["ms", None]},
            "Datetime",
            True,
        ),
        (pl.Date, cs.datetime(), "Date", "Datetime", False),
        (pl.Duration("ms"), cs.duration(), {"Duration": "ms"}, "Duration", True),
        (pl.Null, cs.duration(), "Null", "Duration", False),
    ],
)
def test_concrete_dtype_classification(
    shadow_report, dtype, selector, target, name, expected
):
    q = pl.LazyFrame({"x": [1]}).select(out=dtype.to_dtype_expr().matches(selector))
    assert q.collect_schema() == {"out": pl.Boolean}
    result = q.collect()["out"]
    assert result.dtype == pl.Boolean
    assert result.to_list() == [expected]
    report = shadow_report()
    (schema,) = report["schema_records"]
    (collect,) = report["records"]
    for r in (schema, collect):
        assert r["source_path"] == "Expr.DataTypeFunction.Matches"
        assert r["operation"] == "dtype.matches"
        assert r["family"] == "representation"
        assert r["inputs"] == []
        assert r["parameters"] == {"target": target, "selector": name}
        assert r["diagnostic_kind"] is None
        assert r["oracle"] == r["planned"] == "Boolean"
        assert r["plan_matches"] is True
    assert collect["actual"] == "Boolean"
    assert collect["actual_matches"] is True


@pytest.mark.parametrize(
    ("dtype", "selector", "expected"),
    [
        (pl.List(pl.Int8), cs.list(), True),
        (pl.Array(pl.String, 2), cs.array(width=3), False),
        (pl.Datetime("us", "UTC"), cs.datetime(time_zone="UTC"), True),
        (pl.Duration("ms"), cs.duration("ns"), False),
        (pl.Int8, cs.signed_integer() | cs.float(), True),
    ],
    ids=["list", "array-width", "named-zone", "unit-filter", "selector-tree"],
)
def test_unmodeled_dtype_selectors_stay_unsupported(
    shadow_report, dtype, selector, expected
):
    q = pl.LazyFrame({"x": [1]}).select(out=dtype.to_dtype_expr().matches(selector))
    assert q.collect()["out"].to_list() == [expected]
    (r,) = shadow_report()["records"]
    assert r["source_path"] == "Expr.DataTypeFunction.Matches"
    assert r["parameters"]["selector"] is None
    assert r["diagnostic_kind"] == "Unsupported"
    assert r["diagnostic"].startswith("selector:")
    assert r["oracle"] is None
    assert r["planned"] == r["actual"] == "Boolean"


def test_supported_selector_does_not_resolve_a_nonliteral_dtype(shadow_report):
    q = pl.LazyFrame({"x": [None]}, schema={"x": pl.Duration("ns")}).select(
        out=pl.dtype_of("x").matches(cs.duration())
    )
    assert q.collect()["out"].to_list() == [True]
    (r,) = shadow_report()["records"]
    assert r["source_path"] == "Expr.DataTypeFunction.Matches"
    assert r["parameters"] == {
        "target": {"unavailable": "nonliteral dtype expression"},
        "selector": "Duration",
    }
    assert r["diagnostic_kind"] == "Unsupported"
    assert r["diagnostic"].startswith("target:")
    assert r["oracle"] is None


@pytest.mark.parametrize(
    "selector",
    [cs.by_name("x"), cs.matches("^x$"), cs.by_index(0)],
    ids=["name", "regex", "index"],
)
def test_name_dependent_selectors_are_rejected_before_observation(
    shadow_report, selector
):
    with pytest.raises(TypeError, match="expected datatype based expression"):
        pl.Int8.to_dtype_expr().matches(selector)
    report = shadow_report()
    assert report["schema_records"] == report["records"] == []
