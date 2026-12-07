import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


@pytest.mark.parametrize(
    ("mode", "mapping", "dtype", "oracle", "values"),
    [
        (
            "group_to_rows",
            "groups_to_rows",
            pl.Boolean,
            "Boolean",
            [False, True, False],
        ),
        (
            "join",
            "join",
            pl.List(pl.Boolean),
            {"List": "Boolean"},
            [[False, True]] * 2 + [[False]],
        ),
    ],
)
def test_window_direct_null_mask_has_row_shape(
    shadow_report, mode, mapping, dtype, oracle, values
):
    q = pl.LazyFrame({"g": ["a", "a", "b"], "x": [7, None, 4]}).select(
        out=pl.col("x").is_null().over("g", mapping_strategy=mode)
    )
    assert q.collect_schema() == {"out": dtype}
    out = q.collect()["out"]
    assert out.dtype == dtype and out.to_list() == values
    _assert_row_window(shadow_report(), mapping, oracle, "is_null", "Boolean", "Int64")


@pytest.mark.parametrize(
    ("mode", "mapping", "dtype", "oracle", "values"),
    [
        (
            "group_to_rows",
            "groups_to_rows",
            pl.List(pl.Int16),
            "List(Int16)",
            [[1], None, [1], [9]],
        ),
        (
            "join",
            "join",
            pl.List(pl.List(pl.Int16)),
            {"List": "List(Int16)"},
            [[[1], [1]], [None, [9]], [[1], [1]], [None, [9]]],
        ),
    ],
)
def test_window_forward_fill_keeps_list_values_as_rows(
    shadow_report, mode, mapping, dtype, oracle, values
):
    q = pl.LazyFrame(
        {"g": ["a", "b", "a", "b"], "x": [[1], None, None, [9]]},
        schema={"g": pl.String, "x": pl.List(pl.Int16)},
    ).select(out=pl.col("x").forward_fill().over("g", mapping_strategy=mode))
    assert q.collect_schema() == {"out": dtype}
    out = q.collect()["out"]
    assert out.dtype == dtype and out.to_list() == values
    list_dtype = "List(Int16)"
    _assert_row_window(
        shadow_report(),
        mapping,
        oracle,
        "fill_null_with_strategy",
        list_dtype,
        list_dtype,
    )


def _assert_row_window(report, mapping, oracle, operation, child_dtype, source_dtype):
    for lane in ("schema_records", "records"):
        (root,) = report[lane]
        assert root["source_path"] == "Expr.Over" and root["operation"] == "over"
        assert root["output"] == "out"
        assert root["parameters"]["mapping"] == mapping
        assert root["parameters"]["payload_shape"] == "rows"
        assert root["oracle"] == root["planned"] == oracle
        assert root["diagnostic_kind"] is None and root["plan_matches"] is True
        payload, partition = root["inputs"]
        assert payload["operation"] == operation and payload["oracle"] == child_dtype
        assert payload["inputs"] == [{"column": "x", "dtype": source_dtype}]
        assert partition == {"column": "g", "dtype": "String"}
        if lane == "records":
            assert root["actual"] == oracle
            assert root["actual_matches"] is root["plan_actual_matches"] is True


def test_window_variable_length_payload_is_not_admitted_by_its_dtype(shadow_report):
    q = pl.LazyFrame({"g": ["a", "b", "a", "b"], "x": [1, None, None, 9]}).select(
        out=pl.col("x").drop_nulls().over("g", mapping_strategy="join")
    )
    assert q.collect_schema() == {"out": pl.List(pl.Int64)}
    out = q.collect()["out"]
    assert out.dtype == pl.List(pl.Int64) and out.to_list() == [[1], [9], [1], [9]]
    report = shadow_report()
    for lane in ("schema_records", "records"):
        (root,) = report[lane]
        assert root["source_path"] == "Expr.Over"
        assert root["parameters"]["payload_shape"] is None
        assert root["inputs"][0]["operation"] == "drop_nulls"
        assert root["inputs"][0]["oracle"] == "Int64"
        assert root["diagnostic_kind"] == "Unsupported"
        assert root["oracle"] is root["plan_matches"] is root["actual_matches"] is None
