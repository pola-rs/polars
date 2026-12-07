from datetime import date, datetime
from decimal import Decimal
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


@pytest.mark.parametrize("scope", ["select", "group_by"])
def test_aggregate_root_dtypes(shadow_report, scope):
    domain = pl.Enum(["low", "high"])
    tz = ZoneInfo("Europe/Amsterdam")
    frame = pl.LazyFrame(
        {
            "key": [1, 1, 2],
            "small": [1, None, 2],
            "float": [0.5, 1.5, 2.5],
            "decimal": [Decimal("1.00"), Decimal("2.50"), Decimal("3.00")],
            "date": [date(2026, 1, d) for d in [1, 2, 3]],
            "timestamp": [datetime(2026, 1, d, tzinfo=tz) for d in [1, 2, 3]],
            "category": ["high", "low", "low"],
            "nested": [[1], [2, 3], None],
        },
        schema_overrides={
            "small": pl.UInt8,
            "float": pl.Float32,
            "decimal": pl.Decimal(5, 2),
            "category": domain,
            "nested": pl.List(pl.Int16),
        },
    )
    index = pl.get_index_type()
    cases = {
        "widened": (pl.col("small").sum(), pl.Int64, "sum", "Int64", {}),
        "counted": (
            pl.col("small").count(),
            index,
            "count",
            str(index),
            {"include_nulls": False},
        ),
        "length": (
            pl.col("small").len(),
            index,
            "count",
            str(index),
            {"include_nulls": True},
        ),
        "distinct": (
            pl.col("category").n_unique(),
            index,
            "n_unique",
            str(index),
            {},
        ),
        "std": (pl.col("float").std(ddof=0), pl.Float32, "std", "Float32", {"ddof": 0}),
        "minimum": (
            pl.col("float").nan_min(),
            pl.Float32,
            "min",
            "Float32",
            {"propagate_nans": True},
        ),
        "decimal_sum": (
            pl.col("decimal").sum(),
            pl.Decimal(38, 2),
            "sum",
            {"Decimal": [38, 2]},
            {},
        ),
        "date_median": (
            pl.col("date").median(),
            pl.Datetime("us"),
            "median",
            {"Datetime": ["us", None]},
            {},
        ),
        "timestamp_mean": (
            pl.col("timestamp").mean(),
            pl.Datetime("us", "Europe/Amsterdam"),
            "mean",
            {"Datetime": ["us", "Europe/Amsterdam"]},
            {},
        ),
        "enum_max": (
            pl.col("category").max(),
            domain,
            "max",
            {"Enum": ["low", "high"]},
            {"propagate_nans": False},
        ),
        "first_nested": (
            pl.col("nested").first(ignore_nulls=True),
            pl.List(pl.Int16),
            "first_non_null",
            "List(Int16)",
            {},
        ),
        "packed_nested": (
            pl.col("nested").implode(maintain_order=False),
            pl.List(pl.List(pl.Int16)),
            "implode",
            {"List": "List(Int16)"},
            {"maintain_order": False},
        ),
    }

    exprs = {name: case[0] for name, case in cases.items()}
    if scope == "group_by":
        q = frame.group_by("key").agg(**exprs, implicitly_packed=pl.col("small"))
    else:
        q = frame.select(**exprs)
    expected = {name: case[1] for name, case in cases.items()}
    if scope == "group_by":
        expected = {"key": pl.Int64, **expected, "implicitly_packed": pl.List(pl.UInt8)}
    assert q.collect_schema() == expected
    result = q.collect()
    assert result.schema == expected
    assert result.height == (1 if scope == "select" else 2)

    report = shadow_report()
    for key in ["schema_records", "records"]:
        records = {r["output"]: r for r in report[key]}
        assert records.keys() == cases.keys()
        for name, (_, _, operation, oracle, params) in cases.items():
            r = records[name]
            assert r["scope"] == scope
            assert r["operation"] == f"agg.{operation}"
            assert r["parameters"] == params
            assert r["oracle"] == r["planned"] == oracle
            assert r["plan_matches"] is True
            if key == "records":
                assert r["actual"] == oracle
                assert r["actual_matches"] is True
            else:
                assert r["actual"] is None


def test_aggregate_literal_origins(shadow_report):
    huge = 2**64 + 1
    tiny = pl.Series("tiny", [2, 3], dtype=pl.Int16)
    q = pl.LazyFrame({"key": [1, 1]}).select(
        scalar=pl.lit(2, dtype=pl.UInt8).sum(),
        series=pl.lit(tiny).sum(),
        dynamic=pl.lit(huge).first(),
    )
    assert q.collect().schema == {
        "scalar": pl.Int64,
        "series": pl.Int64,
        "dynamic": pl.Int128,
    }
    scalar, series, dynamic = shadow_report()["records"]
    assert scalar["inputs"] == [{"typed": "UInt8"}]
    assert series["inputs"] == [{"series": "Int16"}]
    assert dynamic["inputs"] == [{"int": str(huge)}]
    assert all(r["actual_matches"] is True for r in [scalar, series, dynamic])


@pytest.mark.parametrize("scope", ["select", "group_by"])
def test_invalid_aggregate_dtype_does_not_get_a_result(shadow_report, scope):
    frame = pl.LazyFrame({"key": [1, 1], "text": ["a", "b"]})
    expr = pl.col("text").sum().alias("out")
    q = frame.select(expr) if scope == "select" else frame.group_by("key").agg(expr)

    with pytest.raises(pl.exceptions.InvalidOperationError, match="sum"):
        q.collect_schema()
    (r,) = shadow_report()["schema_records"]
    assert r["scope"] == scope
    assert r["operation"] == "agg.sum"
    assert r["diagnostic_kind"] == "Invalid"
    assert r["oracle"] is None and r["planned"] is None


def test_item_cardinality_is_not_a_dtype_rejection(shadow_report):
    q = pl.LazyFrame({"x": [1, 2]}, schema={"x": pl.Int16}).select(
        out=pl.col("x").item(allow_empty=True)
    )
    assert q.collect_schema() == {"out": pl.Int16}
    with pytest.raises(pl.exceptions.PolarsError):
        q.collect()
    (r,) = shadow_report()["records"]
    assert r["operation"] == "agg.item"
    assert r["parameters"] == {"allow_empty": True}
    assert r["oracle"] == "Int16"
    assert r["diagnostic_kind"] is None
    assert r["actual"] is None and r["error"] is not None


def test_select_aggregate_does_not_backfill_opaque_dtype(shadow_report):
    q = pl.LazyFrame({"x": [1, 2]}, schema={"x": pl.Int16}).select(
        out=pl.col("x").map_batches(lambda s: s, return_dtype=pl.Int16).sum()
    )
    assert q.collect().schema == {"out": pl.Int64}
    (r,) = shadow_report()["records"]
    assert r["operation"] == "agg.sum"
    assert r["diagnostic_kind"] == "Unsupported"
    assert r["oracle"] is None
