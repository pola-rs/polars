from datetime import datetime
from decimal import Decimal
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


@pytest.mark.parametrize(
    ("requested", "order", "selector"),
    [
        ("*", ["small", "stamp", "items"], "wildcard"),
        (["items", "small"], ["small", "items"], "by_name"),
    ],
)
def test_struct_select_expands_original_operation(
    shadow_report, requested, order, selector
):
    tz = ZoneInfo("Europe/Amsterdam")
    row = {
        "small": 7,
        "stamp": datetime(2026, 1, 1, tzinfo=tz),
        "items": [{"price": Decimal("1.20")}],
    }
    dtypes = {
        "small": pl.Int16,
        "stamp": pl.Datetime("us", str(tz)),
        "items": pl.List(pl.Struct({"price": pl.Decimal(4, 2)})),
    }
    metadata = {
        "small": "Int16",
        "stamp": {"Datetime": ["us", str(tz)]},
        "items": {"List": {"Struct": [["price", {"Decimal": [4, 2]}]]}},
    }
    q = pl.LazyFrame({"s": [row, None]}, schema={"s": pl.Struct(dtypes)}).select(
        pl.col("s").struct.field(requested)
    )
    schema = q.collect_schema()
    assert schema.names() == order
    assert schema == {name: dtypes[name] for name in order}
    out = q.collect()
    assert out.columns == order
    assert out.to_dict(as_series=False) == {name: [row[name], None] for name in order}

    report = shadow_report()
    for source in ("schema_records", "records"):
        assert [r["output"] for r in report[source]] == order
        for i, (name, r) in enumerate(zip(order, report[source], strict=True)):
            assert r["root_index"] == 0 and r["root_count"] == 1
            assert r["expansion_index"] == i
            assert r["operation"] == "struct.select_fields"
            assert r["source_path"] == "Expr.Function.StructExpr.SelectFields"
            assert r["parameters"] == {"selector": selector, "field": name}
            assert r["inputs"] == [
                {
                    "column": "s",
                    "dtype": {
                        "Struct": [[field, dt] for field, dt in metadata.items()]
                    },
                }
            ]
            assert r["oracle"] == metadata[name]
            assert r["aliases"] == []
            assert r["plan_matches"] is True
            if source == "records":
                assert r["actual_matches"] is True


@pytest.mark.parametrize(
    ("expr", "columns"),
    [
        (pl.col("s").struct.field("^x.*$"), ["x1", "x2"]),
        (pl.col("s").struct.field("*", "x1"), ["x1", "x2"]),
        (pl.col("s").struct.field("x1", "x1"), ["x1"]),
        (pl.col("s").struct[0], ["x1"]),
        (pl.all(), ["s"]),
    ],
    ids=["regex", "compound", "duplicate", "index", "bare-selector"],
)
def test_struct_selector_gaps_are_not_credited_as_expansion(
    shadow_report, expr, columns
):
    q = pl.LazyFrame({"s": [{"x1": 1, "x2": 2}]}).select(expr)
    assert q.collect_schema().names() == columns
    assert q.collect().columns == columns
    report = shadow_report()
    assert all(
        r.get("expansion_index") is None
        for source in ("schema_records", "records")
        for r in report[source]
    )


@pytest.mark.parametrize(
    ("expr", "error"),
    [
        (pl.col("s").struct.field("*").alias("renamed"), pl.exceptions.DuplicateError),
        (pl.col("s").struct.field("x1", "missing"), pl.exceptions.ColumnNotFoundError),
    ],
    ids=["alias", "missing-field"],
)
def test_struct_expansion_is_all_or_none(shadow_report, expr, error):
    q = pl.LazyFrame({"s": [{"x1": 1, "x2": 2}]}).select(expr)
    with pytest.raises(error):
        q.collect_schema()
    assert all(
        r.get("expansion_index") is None for r in shadow_report()["schema_records"]
    )


def test_struct_expansion_requires_sole_root(shadow_report):
    q = pl.LazyFrame({"s": [{"a": 3}], "other": [9]}).select(
        pl.col("s").struct.field("*"), pl.col("other").sum()
    )
    assert q.collect().to_dict(as_series=False) == {"a": [3], "other": [9]}
    assert all(r.get("expansion_index") is None for r in shadow_report()["records"])


def test_struct_explicit_name_still_bounds_full_receiver_metadata(shadow_report):
    large_name = "x" * (16 * 1024 + 1)
    q = pl.LazyFrame({"s": [{"small": 5, large_name: 0}]}).select(
        pl.col("s").struct.field(["small"])
    )
    assert q.collect().to_dict(as_series=False) == {"small": [5]}
    assert not shadow_report()["records"]


def test_single_named_field_keeps_its_distinct_original_path(shadow_report):
    q = pl.LazyFrame({"s": [{"a": 5}]}).select(pl.col("s").struct.field("a"))
    assert q.collect().to_dict(as_series=False) == {"a": [5]}
    (r,) = shadow_report()["records"]
    assert r.get("expansion_index") is None
    assert r["source_path"] == "Expr.Function.StructExpr.FieldByName"
    assert r["operation"] == "struct.field"
