import os

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def assert_window(report, operation, variant, shape, output):
    for lane in ("schema_records", "records"):
        (root,) = report[lane]
        assert root["family"] == "window" and root["operation"] == operation
        assert root["source_path"] == f"Expr.{variant}"
        assert root["output"] == output
        assert root["parameters"]["payload_shape"] == shape
        assert root["diagnostic_kind"] is None
        assert root["plan_matches"] is True
        assert root["actual_matches"] is (True if lane == "records" else None)
        if lane == "records":
            assert root["plan_actual_matches"] is True


def test_window_order_and_partition_inputs_are_independent(shadow_report):
    q = pl.LazyFrame(
        {"g": ["a", "a", "b"], "h": [1, 1, 2], "ord": [2, 1, 1], "x": [10, 20, 30]}
    ).select(
        pl.col("x").first().over("g", "h", order_by="ord").alias("out"),
    )
    assert q.collect_schema() == {"out": pl.Int64}
    out = q.collect()["out"]
    assert out.dtype == pl.Int64 and out.to_list() == [20, 20, 30]
    report = shadow_report()
    assert_window(report, "over", "Over", "scalar", "out")
    (root,) = report["records"]
    assert root["parameters"]["mapping"] == "groups_to_rows"
    assert root["parameters"]["partition_count"] == 2
    assert root["parameters"]["order_by"]["descending"] is False
    payload, group, subgroup, order = root["inputs"]
    assert payload["operation"] == "agg.first" and payload["oracle"] == "Int64"
    assert (group["column"], subgroup["column"], order["column"]) == ("g", "h", "ord")
    assert (group["dtype"], subgroup["dtype"], order["dtype"]) == (
        "String",
        "Int64",
        "Int64",
    )


@pytest.mark.parametrize(
    ("mode", "dtype", "values"),
    [
        ("join", pl.List(pl.Int64), [[10, 20], [10, 20], [30]]),
        ("explode", pl.Int64, [10, 20, 30]),
    ],
)
def test_column_window_packs_only_for_join(mode, dtype, values, shadow_report):
    q = pl.LazyFrame({"g": ["a", "a", "b"], "x": [10, 20, 30]}).select(
        pl.col("x").alias("payload").over("g", mapping_strategy=mode).alias("out"),
    )
    assert q.collect_schema() == {"out": dtype}
    out = q.collect()["out"]
    assert out.dtype == dtype and out.to_list() == values
    report = shadow_report()
    assert_window(report, "over", "Over", "rows", "out")
    assert report["records"][0]["parameters"]["mapping"] == mode
    assert report["records"][0]["inputs"][0]["aliases"] == ["payload"]


def test_window_scalar_list_is_not_a_row_sequence(shadow_report):
    q = pl.LazyFrame({"g": ["a", "a", "b"], "x": [10, 20, 30]}).select(
        pl.col("x").implode().over("g").alias("out"),
    )
    assert q.collect_schema() == {"out": pl.List(pl.Int64)}
    out = q.collect()["out"]
    assert out.dtype == pl.List(pl.Int64) and out.to_list() == [
        [10, 20],
        [10, 20],
        [30],
    ]
    report = shadow_report()
    assert_window(report, "over", "Over", "scalar", "out")
    assert report["records"][0]["inputs"][0]["operation"] == "agg.implode"


def test_window_scalar_explode_is_one_value_per_group(shadow_report):
    q = pl.LazyFrame({"g": ["a", "a", "b"], "x": [10, 20, 99]}).select(
        pl.col("x").sum().over("g", mapping_strategy="explode").alias("out"),
    )
    assert q.collect_schema() == {"out": pl.Int64}
    out = q.collect()["out"]
    assert out.dtype == pl.Int64 and out.to_list() == [30, 99]
    assert_window(shadow_report(), "over", "Over", "scalar", "out")


@pytest.mark.parametrize("scalar", [False, True])
def test_rolling_packs_rows_but_not_aggregation(scalar, shadow_report):
    frame = pl.LazyFrame({"idx": [0, 1, 2], "x": [10, 20, 30]})
    payload = pl.col("x").sum() if scalar else pl.col("x")
    q = frame.select(payload.rolling("idx", period="2i"))
    dtype = pl.Int64 if scalar else pl.List(pl.Int64)
    values = [10, 30, 50] if scalar else [[10], [10, 20], [20, 30]]
    assert q.collect_schema() == {"x": dtype}
    out = q.collect()["x"]
    assert out.dtype == dtype and out.to_list() == values
    report = shadow_report()
    assert_window(report, "rolling", "Rolling", "scalar" if scalar else "rows", "x")
    (root,) = report["records"]
    assert root["inputs"][1] == {"column": "idx", "dtype": "Int64"}
    assert root["parameters"]["period"]["parsed_int"] is True
    assert root["parameters"]["offset"]["negative"] is True


def test_window_opaque_payload_is_untyped_without_calling_it(shadow_report):
    calls = []

    def opaque(series):
        calls.append(True)
        return series

    q = pl.LazyFrame({"g": ["a", "a", "b"], "x": [10, 20, 30]}).select(
        out=pl.col("x").map_batches(opaque, return_dtype=pl.Int64).over("g")
    )
    assert q.collect_schema() == {"out": pl.Int64}
    assert not calls
    (record,) = shadow_report()["schema_records"]
    assert record["operation"] == "over"
    assert record["parameters"]["payload_shape"] is None
    assert record["diagnostic_kind"] == "Unsupported"
    assert record["oracle"] is None and record["plan_matches"] is None


def test_window_known_payload_dtype_does_not_prove_shape(shadow_report):
    payload = pl.col("x").sum() + pl.col("x").sum()
    q = pl.LazyFrame({"g": ["a", "a", "b"], "x": [10, 20, 30]}).select(
        out=payload.over("g", mapping_strategy="join")
    )
    assert q.collect_schema() == {"out": pl.Int64}
    (record,) = shadow_report()["schema_records"]
    assert record["inputs"][0]["oracle"] == "Int64"
    assert record["parameters"]["payload_shape"] is None
    assert record["diagnostic_kind"] == "Unsupported"
    assert record["oracle"] is None and record["plan_matches"] is None


def test_window_scalar_join_is_deferred_for_both_input_heights(shadow_report):
    df = pl.DataFrame({"g": ["a", "a", "b"], "x": [10, 20, 30]})
    root = pl.col("x").sum().over("g", mapping_strategy="join").alias("out")
    for frame in (df, df.clear()):
        assert frame.lazy().select(root).collect_schema() == {"out": pl.Int64}
    report = shadow_report()
    assert len(report["schema_records"]) == 2
    for record in report["schema_records"]:
        assert record["parameters"]["payload_shape"] == "scalar"
        assert record["parameters"]["mapping"] == "join"
        assert record["diagnostic_kind"] == "Unsupported"
        assert record["oracle"] is None and record["plan_matches"] is None

    if os.environ.get("POLARS_ENGINE_AFFINITY") == "in-memory":
        # Show the legacy discrepancy after ending observation, not as type evidence.
        assert df.lazy().select(root).collect().schema == {"out": pl.Int64}
        assert df.clear().lazy().select(root).collect().schema == {
            "out": pl.List(pl.Int64)
        }
