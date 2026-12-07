import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def assert_join_reports(report, *, shape, operation, intrinsic, planned, actual):
    (schema,) = report["schema_records"]
    (collect,) = report["records"]
    for r in (schema, collect):
        assert r["source_path"] == "Expr.Over"
        assert r["family"] == "window" and r["operation"] == "over"
        assert r["parameters"]["mapping"] == "join"
        assert r["parameters"]["payload_shape"] == shape
        assert r["output"] == "out" and r["aliases"] == ["out"]
        assert r["diagnostic_kind"] is None
        assert r["oracle"] == r["planned"] == planned
        assert r["plan_matches"] is True
        payload, partition = r["inputs"]
        if operation is None:
            assert payload == {"column": "x", "dtype": intrinsic}
        else:
            assert payload["operation"] == operation and payload["oracle"] == intrinsic
        assert partition == {"column": "g", "dtype": "Int64"}
    assert schema["source"] == "schema" and schema["phase"] == "planned"
    assert schema["actual"] is None and schema["actual_matches"] is None
    assert collect["source"] == "collect" and collect["phase"] == "returned"
    assert collect["error"] is None and collect["actual"] == actual
    assert collect["actual_matches"] is (actual == planned)
    assert collect["plan_actual_matches"] is (actual == planned)


@pytest.mark.parametrize(
    ("reduction", "empty", "dtype", "values"),
    [
        ("sum", False, pl.Int64, [30, 30, 99]),
        ("implode", False, pl.List(pl.Int64), [[10, 20], [10, 20], [99]]),
        (None, False, pl.List(pl.Int64), [[10, 20], [10, 20], [99]]),
        (None, True, pl.List(pl.Int64), []),
    ],
)
def test_join_packages_only_rows(reduction, empty, dtype, values, shadow_report):
    frame = pl.DataFrame({"g": [1, 1, 2], "x": [10, 20, 99]})
    if empty:
        frame = frame.clear()
    payload = pl.col("x")
    if reduction is not None:
        payload = getattr(payload, reduction)()
    q = frame.lazy().select(out=payload.over("g", mapping_strategy="join"))

    assert q.collect_schema() == {"out": dtype}
    out = q.collect()["out"]
    assert out.dtype == dtype and out.to_list() == values
    intrinsic = "List(Int64)" if reduction == "implode" else "Int64"
    planned = "Int64" if reduction == "sum" else "List(Int64)"
    assert_join_reports(
        shadow_report(),
        shape="rows" if reduction is None else "scalar",
        operation=None if reduction is None else f"agg.{reduction}",
        intrinsic=intrinsic,
        planned=planned,
        actual=planned,
    )


@pytest.mark.parametrize(
    ("reduction", "dtype", "intrinsic", "legacy_actual"),
    [
        ("sum", pl.Int64, "Int64", "List(Int64)"),
        ("implode", pl.List(pl.Int64), "List(Int64)", {"List": "List(Int64)"}),
    ],
)
@pytest.mark.shadow_finding_probe
def test_empty_scalar_join_reports_dtype_disagreement(
    reduction, dtype, intrinsic, legacy_actual, shadow_report, request
):
    if not request.config.getoption("--dtype-shadow-report-only", default=False):
        pytest.skip(
            "report-only probe for the empty scalar Join result; no whole-operation exemption"
        )
    frame = pl.DataFrame(schema={"g": pl.Int64, "x": pl.Int64})
    payload = getattr(pl.col("x"), reduction)()
    q = frame.lazy().select(out=payload.over("g", mapping_strategy="join"))

    assert q.collect_schema() == {"out": dtype}
    out = q.collect()["out"]
    assert out.is_empty()
    # A corrected engine can agree. If it does not, keep the exact returned
    # mismatch in the report; the strict observer gate still sees the finding.
    actual = intrinsic
    if out.dtype != dtype:
        assert out.dtype == pl.List(dtype)
        actual = legacy_actual
    assert_join_reports(
        shadow_report(),
        shape="scalar",
        operation=f"agg.{reduction}",
        intrinsic=intrinsic,
        planned=intrinsic,
        actual=actual,
    )
