from datetime import date

import polars as pl
import polars.selectors as cs
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


@pytest.mark.parametrize(
    ("variant", "operation"),
    [("List", "list.eval"), ("ListAgg", "list.agg"), ("Array", "array.eval")],
)
def test_direct_element_transforms_preserve_row_shape(
    shadow_report, variant, operation
):
    rows = [[1, None, 2], [None, 3, None], None]
    if variant != "Array":
        rows.append([])
    payload = pl.Array(pl.Int16, 3) if variant == "Array" else pl.List(pl.Int16)
    frame = pl.LazyFrame({"xs": rows}, schema={"xs": payload})
    xs = pl.col("xs")
    evaluate = {"List": xs.list.eval, "ListAgg": xs.list.agg, "Array": xs.arr.eval}[
        variant
    ]
    e = pl.element()
    q = frame.select(
        mask=evaluate(e.is_null()),
        rev=evaluate(e.reverse()),
        forward=evaluate(e.forward_fill()),
        backward=evaluate(e.backward_fill()),
    )
    mask_dtype = pl.Array(pl.Boolean, 3) if variant == "Array" else pl.List(pl.Boolean)
    schema = {
        "mask": mask_dtype,
        "rev": payload,
        "forward": payload,
        "backward": payload,
    }
    expected = [
        ([False, True, False], [2, None, 1], [1, 1, 2], [1, 2, 2]),
        ([True, False, True], [None, 3, None], [None, 3, 3], [3, 3, None]),
        (None, None, None, None),
    ]
    if variant != "Array":
        expected.append(([], [], [], []))
    assert q.collect_schema() == schema
    out = q.collect()
    assert out.schema == schema and out.rows() == expected

    report = shadow_report()
    for lane in ("schema_records", "records"):
        roots = report[lane]
        assert [r["output"] for r in roots] == list(schema)
        for r, child_op, dtype in zip(
            roots,
            (
                "is_null",
                "reverse",
                "fill_null_with_strategy",
                "fill_null_with_strategy",
            ),
            ("Boolean", "Int16", "Int16", "Int16"),
            strict=True,
        ):
            assert (
                r["source_path"] == f"Expr.Eval.{variant}"
                and r["operation"] == operation
            )
            body = r["inputs"][1]
            assert body["operation"] == child_op and body["oracle"] == dtype
            assert body["inputs"] == [{"binding": "element", "dtype": "Int16"}]
            if variant == "Array":
                oracle = {"Array": [dtype, 3]}
            else:
                oracle = {"List": "Boolean"} if dtype == "Boolean" else "List(Int16)"
            assert r["oracle"] == r["planned"] == oracle
            assert r["diagnostic_kind"] is None and r["plan_matches"] is True
            if lane == "records":
                assert r["actual"] == oracle and r["actual_matches"] is True
        assert roots[2]["inputs"][1]["parameters"]["strategy"] == "forward"
        assert roots[3]["inputs"][1]["parameters"]["strategy"] == "backward"


def test_prefixed_list_agg_preserves_nested_row_values(shadow_report):
    frame = pl.DataFrame(
        {"key": [1, 1, 2], "xs": [[1], [2, 3], []]},
        schema={"key": pl.UInt8, "xs": pl.List(pl.Int16)},
    )
    grouped = frame.group_by("key", maintain_order=True).agg(pl.all())
    q = grouped.lazy().select(
        "key",
        (~cs.by_name("key")).list.agg(pl.element().reverse()).name.prefix("basic_"),
    )
    schema = {"key": pl.UInt8, "basic_xs": pl.List(pl.List(pl.Int16))}
    assert q.collect_schema() == schema
    out = q.collect()
    assert out.schema == schema and out.rows() == [(1, [[2, 3], [1]]), (2, [[]])]
    report = shadow_report()
    for lane in ("schema_records", "records"):
        (root,) = [r for r in report[lane] if r["source_path"] == "Expr.Eval.ListAgg"]
        assert root["output"] == "basic_xs"
        assert (root["root_index"], root["expansion_index"]) == (1, 0)
        assert root["name_wrappers"] == ["RenameAlias"]
        body = root["inputs"][1]
        assert body["operation"] == "reverse" and body["oracle"] == "List(Int16)"
        assert body["inputs"] == [{"binding": "element", "dtype": "List(Int16)"}]
        assert root["oracle"] == {"List": "List(Int16)"}
        assert root["plan_matches"] is True
        if lane == "records":
            assert root["actual_matches"] is True


def test_known_row_shape_does_not_backfill_a_body_dtype(shadow_report):
    q = pl.LazyFrame({"xs": [[0, 1]]}, schema={"xs": pl.List(pl.Int32)}).select(
        pl.col("xs").list.agg(pl.element().reverse().cast(pl.Date))
    )
    assert q.collect_schema() == {"xs": pl.List(pl.Date)}
    assert q.collect()["xs"].to_list() == [[date(1970, 1, 2), date(1970, 1, 1)]]
    report = shadow_report()
    for lane in ("schema_records", "records"):
        (root,) = report[lane]
        assert root["source_path"] == "Expr.Eval.ListAgg"
        cast = root["inputs"][1]
        assert cast["operation"] == "cast" and cast["diagnostic_kind"] == "Unsupported"
        assert cast["inputs"][0]["operation"] == "reverse"
        assert cast["inputs"][0]["oracle"] == "Int32"
        assert root["diagnostic_kind"] == "Unsupported" and root["oracle"] is None


@pytest.mark.parametrize("variant", ["List", "ListAgg", "Array"])
def test_variable_length_body_needs_shape_only_for_agg_or_fixed_array(
    shadow_report, variant
):
    dtype = pl.Array(pl.Int16, 3) if variant == "Array" else pl.List(pl.Int16)
    frame = pl.LazyFrame(
        {"xs": [[1, None, 2], [None, 3, None], None]}, schema={"xs": dtype}
    )
    xs = pl.col("xs")
    body = pl.element().drop_nulls()
    if variant == "Array":
        fixed = frame.select(xs.arr.eval(body))
        with pytest.raises(pl.exceptions.InvalidOperationError, match="as_list"):
            fixed.collect_schema()
        expr = xs.arr.eval(body, as_list=True)
    elif variant == "List":
        expr = xs.list.eval(body)
    else:
        expr = xs.list.agg(body)
    q = frame.select(expr)
    assert q.collect_schema() == {"xs": pl.List(pl.Int16)}
    out = q.collect()["xs"]
    assert out.dtype == pl.List(pl.Int16) and out.to_list() == [[1, 2], [3], None]

    report = shadow_report()
    for lane in ("schema_records", "records"):
        roots = report[lane]
        assert len(roots) == (
            2 if variant == "Array" and lane == "schema_records" else 1
        )
        for r in roots:
            assert r["source_path"] == f"Expr.Eval.{variant}"
            if variant == "List" or r["parameters"].get("as_list"):
                assert r["oracle"] == r["planned"] == "List(Int16)"
                assert r["plan_matches"] is True
                if lane == "records":
                    assert r["actual_matches"] is True
                continue
            assert r["inputs"][1] == {
                "unavailable": "scoped body shape is not independently known"
            }
            assert r["diagnostic_kind"] == "Unsupported"
            assert r["oracle"] is r["plan_matches"] is r["actual_matches"] is None
