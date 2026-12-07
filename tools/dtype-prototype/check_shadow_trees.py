import json
import os
import subprocess
import sys

import pytest
from dtype_shadow import classify
from dtype_shadow import shadow_report as shadow_report

import polars as pl


def test_nested_named_field_at_schema_and_collect(shadow_report):
    lf = pl.LazyFrame(
        {"rows": [[{"n": 2}]], "idx": [0], "extra": [3]},
        schema={
            "rows": pl.List(pl.Struct({"n": pl.Int32})),
            "idx": pl.Int32,
            "extra": pl.Int64,
        },
    )
    field = pl.col("rows").list.get("idx").struct.field("n")
    q = lf.select(field, total=field + pl.col("extra"))
    assert q.collect_schema() == {"n": pl.Int32, "total": pl.Int64}
    assert q.collect().to_dict(as_series=False) == {"n": [2], "total": [5]}
    report = shadow_report()
    assert len(report["records"]) == 2, "nested roots must be independently typed"
    assert len(report["schema_records"]) == 2
    for records in [report["records"], report["schema_records"]]:
        field_call, total = records
        assert field_call["operation"] == "struct.field"
        assert field_call["parameters"] == {"field": "n"}
        child = field_call["inputs"][0]
        assert child["operation"] == "list.get"
        assert child["parameters"] == {"null_on_oob": False}
        assert total["inputs"][0]["oracle"] == "Int32"
        assert total["oracle"] == total["planned"] == "Int64"
        assert total["plan_matches"] is True
    assert report["schema_records"][1]["actual"] is None
    assert report["records"][1]["actual_matches"] is True


def test_opaque_child_keeps_parent_unresolved(shadow_report):
    calls = []

    def opaque(s):
        calls.append(True)
        return s

    q = pl.LazyFrame({"xs": [[1]], "i": [0]}).select(
        out=pl.col("xs").list.get(
            pl.col("i").map_batches(opaque, return_dtype=pl.Int64)
        )
        + pl.col("i")
    )
    assert q.collect_schema() == {"out": pl.Int64}
    assert not calls
    assert q.collect()["out"].to_list() == [1]
    assert len(calls) == 1
    (root,) = shadow_report()["records"]
    assert root["operation"] == "add"
    assert root["oracle"] is None and root["diagnostic_kind"] == "Unsupported"
    assert root["inputs"][0]["diagnostic_kind"] == "Unsupported"
    assert root["inputs"][0]["inputs"][1] == {"unavailable": "opaque expression"}


def test_plan_only_and_value_error(shadow_report):
    q = pl.LazyFrame({"xs": [[1]], "i": [7]}).select(out=pl.col("xs").list.get("i"))
    assert q.collect_schema()["out"] == pl.Int64
    with pytest.raises(pl.exceptions.PolarsError, match="out of bounds"):
        q.collect()
    report = shadow_report()
    (schema,) = report["schema_records"]
    (execution,) = report["records"]
    assert schema["source"] == "schema" and schema["actual"] is None
    assert classify(schema) == {"typed": 1, "plan-only": 1}
    assert execution["phase"] == "planned" and execution["actual"] is None
    outcome = classify(execution)
    assert outcome["typed"] == outcome["no-result"] == outcome["execution-error"] == 1
    assert not outcome["Invalid"]


def test_schema_only_without_collect(shadow_report):
    q = pl.LazyFrame({"xs": [[1]], "i": [0]}).select(out=pl.col("xs").list.get("i"))
    assert q.collect_schema()["out"] == pl.Int64
    report = shadow_report()
    assert report["collects"] == 0 and not report["records"]
    assert report["schemas"] == 1
    (record,) = report["schema_records"]
    assert record["plan_matches"] is True
    assert record["actual_matches"] is None


def test_stacked_root_aliases(shadow_report):
    lf = pl.LazyFrame({"f": [4.0]}, schema={"f": pl.Float32})
    assert lf.select(out=(pl.col("f") / 2).alias("inner")).collect()["out"].item() == 2
    (r,) = shadow_report()["records"]
    assert (r["output"], r["aliases"]) == ("out", ["out", "inner"])
    assert r["oracle"] == "Float32" and r["actual_matches"] is True


def test_folded_child_alias_is_not_the_known_call(shadow_report):
    lf = pl.LazyFrame({"x": [1]}, schema={"x": pl.UInt8})
    q = lf.select(pl.col("x") + (pl.lit(300) + pl.lit(-1)).alias("different"))
    assert q.collect_schema() == {"x": pl.Int16}
    (r,) = shadow_report()["schema_records"]
    child = r["inputs"][1]
    assert child["operation"] == "add" and child["aliases"] == ["different"]
    assert child["oracle"] is None


def test_experimental_auto_streaming_gap():
    code = """
import polars as pl
import polars._plr as plr
q = pl.LazyFrame({"f": [4.]}, schema={"f": pl.Float32}).select(out=pl.col("f") / 2)
plr._dtype_shadow_start()
assert q.collect(engine="in-memory")["out"].item() == 2
print(plr._dtype_shadow_finish())
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=os.environ | {"POLARS_AUTO_STREAMING": "1", "POLARS_FORCE_STREAMING": "0"},
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(proc.stdout)
    assert report["collects"] == report["auto_streaming_bypasses"] == 1
    assert not report["records"]


def test_domain_metadata_survives_nested_lookup(shadow_report):
    domain = pl.Enum(["no", "yes"])
    # Structural projection has no enum contract; the equality rule must not
    # backfill the child with the planner's field, even when both domains match.
    q = pl.LazyFrame(
        {"s": [{"x": "no"}], "y": ["yes"]},
        schema={"s": pl.Struct({"x": domain}), "y": domain},
    ).select(out=pl.col("s").struct.field("x") == pl.col("y"))
    assert q.collect()["out"].to_list() == [False]
    (record,) = shadow_report()["records"]
    assert record["operation"] == "eq"
    assert record["diagnostic_kind"] == "Unsupported"
    left, right = record["inputs"]
    assert left["diagnostic_kind"] == "Unsupported"
    assert left["inputs"][0]["dtype"] == {"Struct": [["x", {"Enum": ["no", "yes"]}]]}
    assert right == {"column": "y", "dtype": {"Enum": ["no", "yes"]}}
    assert record["plan_actual_matches"] is True
    assert record["actual_matches"] is None


def test_decimal_result_feeds_coalesce(shadow_report):
    from decimal import Decimal

    q = pl.LazyFrame(
        {"d": [Decimal("1.50")], "i": [2], "fill": [Decimal("0.001")]},
        schema={"d": pl.Decimal(3, 2), "i": pl.Int64, "fill": pl.Decimal(5, 3)},
    ).select(out=pl.coalesce(pl.col("d") + pl.col("i"), "fill"))
    assert q.collect()["out"].to_list() == [Decimal("3.500")]
    (r,) = shadow_report()["records"]
    assert r["operation"] == "coalesce" and r["family"] == "arithmetic"
    assert r["inputs"][0]["oracle"] == {"Decimal": [38, 2]}
    assert r["oracle"] == {"Decimal": [38, 3]}
    assert r["actual_matches"] is True


@pytest.mark.parametrize(
    ("duration", "timestamp", "planned_unit"),
    [
        ("ms", "ms", "ms"),
        ("ms", "us", "ms"),
        ("ms", "ns", "ms"),
        ("us", "ms", "ms"),
        ("us", "us", "us"),
        ("us", "ns", "us"),
        ("ns", "ms", "ms"),
        ("ns", "us", "us"),
        ("ns", "ns", "ns"),
    ],
)
def test_reverse_timestamp_on_all_null_columns(
    shadow_report, duration, timestamp, planned_unit
):
    # test_lazy_collect_schema_matches_computed_schema returns on this execution error.
    q = pl.LazyFrame(
        {"col0": [None], "col1": [None]},
        schema={"col0": pl.Duration(duration), "col1": pl.Datetime(timestamp)},
    ).select(pl.col("col0") - pl.col("col1"))
    with pytest.raises(
        pl.exceptions.InvalidOperationError, match="sub operation not supported"
    ):
        q.collect()
    (r,) = shadow_report()["records"]
    assert r["diagnostic_kind"] == "Invalid"
    assert r["planned"] == {"Datetime": [planned_unit, None]}
    assert r["error"] == "InvalidOperation" and r["actual"] is None
