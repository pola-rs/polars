import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize(
    ("mode", "ordered", "values"),
    [
        ("group_to_rows", False, [30, 8, 30, 90, 9, None]),
        ("group_to_rows", True, [10, 8, 10, None, 9, None]),
        ("join", True, [[8, 10, 10]] * 3 + [[9, None]] * 2 + [[None]]),
        ("explode", False, [30, 8, 30, 90, 9, None]),
    ],
)
def test_window_fills_rows_from_a_group_scalar(
    empty, mode, ordered, values, shadow_report
):
    frame = pl.DataFrame(
        {
            "g": [1, 1, 1, 2, 2, 3],
            "ord": [2, 1, 3, 2, 1, 1],
            "x": [None, 8, None, None, 9, None],
            "fill": [30, 10, 40, 90, None, None],
        }
    )
    if empty:
        frame = frame.clear()
    payload = pl.col("x").fill_null(pl.col("fill").first()).alias("payload")
    q = frame.lazy().select(
        out=payload.over(
            "g", order_by="ord" if ordered else None, mapping_strategy=mode
        )
    )
    dtype, tag = (
        (pl.List(pl.Int64), "List(Int64)") if mode == "join" else (pl.Int64, "Int64")
    )
    assert q.collect_schema() == {"out": dtype}
    out = q.collect()["out"]
    assert out.dtype == dtype and out.to_list() == ([] if empty else values)

    report = shadow_report()
    for lane in ("schema_records", "records"):
        (root,) = report[lane]
        assert root["source_path"] == "Expr.Over"
        assert root["family"] == "window" and root["operation"] == "over"
        assert root["output"] == "out" and root["aliases"] == ["out"]
        assert root["parameters"]["mapping"] == (
            "groups_to_rows" if mode == "group_to_rows" else mode
        )
        assert root["parameters"]["payload_shape"] == "rows"
        assert (root["parameters"]["order_by"] is not None) is ordered
        assert root["diagnostic_kind"] is None
        assert root["oracle"] == root["planned"] == tag
        assert root["plan_matches"] is True
        if lane == "records":
            assert root["actual"] == tag
            assert root["actual_matches"] is True
            assert root["plan_actual_matches"] is True
        child, group, *order = root["inputs"]
        assert child["operation"] == "fill_null" and child["aliases"] == ["payload"]
        assert child["oracle"] == "Int64"
        receiver, reduction = child["inputs"]
        assert receiver == {"column": "x", "dtype": "Int64"}
        assert reduction["operation"] == "agg.first" and reduction["oracle"] == "Int64"
        assert reduction["inputs"] == [{"column": "fill", "dtype": "Int64"}]
        assert group == {"column": "g", "dtype": "Int64"}
        assert order == ([{"column": "ord", "dtype": "Int64"}] if ordered else [])


@pytest.mark.parametrize(
    "fill", [pl.col("fill"), pl.col("fill").reverse().first()], ids=["rows", "computed"]
)
def test_window_fill_null_shape_requires_the_proven_scalar_peer(fill, shadow_report):
    q = pl.LazyFrame({"g": [1, 1, 2], "x": [None, 2, None], "fill": [7, 8, 9]}).select(
        out=pl.col("x").fill_null(fill).over("g", mapping_strategy="join")
    )
    assert q.collect_schema() == {"out": pl.List(pl.Int64)}
    (root,) = shadow_report()["schema_records"]
    assert root["source_path"] == "Expr.Over"
    assert root["inputs"][0]["oracle"] == "Int64"
    assert root["parameters"]["payload_shape"] is None
    assert root["diagnostic_kind"] == "Unsupported"
    assert root["diagnostic"] == "window payload shape is not independently known"
    assert root["oracle"] is None
