import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


@pytest.mark.parametrize(
    ("reduce", "mapping", "alias", "dtype", "oracle", "expected"),
    [
        ("first", "group_to_rows", "out", pl.Int16, "Int16", [4]),
        ("last", "group_to_rows", None, pl.Int16, "Int16", [9]),
        ("last", "join", "out", pl.List(pl.Int16), "List(Int16)", [[4, 9, 9]]),
    ],
)
def test_select_first_last_of_forward_fill_over(
    shadow_report, reduce, mapping, alias, dtype, oracle, expected
):
    frame = pl.DataFrame(
        {"g": [1, 2, 1, 2, 1], "x": [4, 8, 9, 7, None]},
        schema={"g": pl.UInt8, "x": pl.Int16},
    )
    x = pl.col("x").forward_fill().over("g", mapping_strategy=mapping)
    expr = getattr(x, reduce)()
    if alias is not None:
        expr = expr.alias(alias)
    name = alias or "x"
    assert frame.lazy().select(expr).collect_schema() == {name: dtype}
    out = frame.select(expr)
    assert out.schema == {name: dtype}
    assert out[name].to_list() == expected

    report = shadow_report()
    for lane in ("schema_records", "records"):
        (root,) = report[lane]
        over = _assert_select(root, reduce, name, alias, oracle)
        assert over["parameters"] == {
            "mapping": "groups_to_rows" if mapping == "group_to_rows" else "join",
            "payload_shape": "rows",
            "partition_count": 1,
            "order_by": None,
            "may_reorder": False,
        }
        payload, partition = over["inputs"]
        assert partition == {"column": "g", "dtype": "UInt8"}
        assert payload["operation"] == "fill_null_with_strategy"
        assert payload["parameters"] == {"strategy": "forward", "limit": None}
        assert payload["oracle"] == "Int16"
        assert payload["inputs"] == [{"column": "x", "dtype": "Int16"}]


@pytest.mark.parametrize(
    ("shape", "dtype", "oracle", "expected"),
    [
        ("scalar", pl.List(pl.Int16), "List(Int16)", [[8]]),
        ("rows", pl.List(pl.List(pl.Int16)), {"List": "List(Int16)"}, [[[8], [4]]]),
    ],
)
def test_ordered_join_distinguishes_list_values_from_list_packaging(
    shadow_report, shape, dtype, oracle, expected
):
    q = pl.LazyFrame(
        {"g": [1, 2, 1], "k": [3, 0, 1], "x": [[4], [7], [8]]},
        schema={"g": pl.UInt8, "k": pl.Int8, "x": pl.List(pl.Int16)},
    )
    payload = pl.col("x")
    if shape == "scalar":
        payload = payload.first()
    q = q.select(payload.over("g", order_by="k", mapping_strategy="join").first())
    assert q.collect_schema() == {"x": dtype}
    out = q.collect()
    assert out.schema == {"x": dtype}
    assert out["x"].to_list() == expected
    for lane in ("schema_records", "records"):
        (root,) = shadow_report()[lane]
        over = _assert_select(root, "first", "x", None, oracle)
        assert over["parameters"]["payload_shape"] == shape
        assert over["parameters"]["mapping"] == "join"
        assert over["parameters"]["order_by"]["descending"] is False
        child, partition, order = over["inputs"]
        assert partition == {"column": "g", "dtype": "UInt8"}
        assert order == {"column": "k", "dtype": "Int8"}
        column = {"column": "x", "dtype": "List(Int16)"}
        if shape == "scalar":
            assert (
                child["operation"] == "agg.first" and child["oracle"] == "List(Int16)"
            )
            assert child["inputs"] == [column]
        else:
            assert child == column


def _assert_select(root, reduce, name, alias, oracle):
    assert root["scope"] == "select"
    assert root["root_count"] == 1 and root["root_index"] == 0
    assert root["source_path"] == f"Expr.Agg.{reduce.capitalize()}"
    assert root["operation"] == f"agg.{reduce}"
    assert root["output"] == name and root["aliases"] == ([alias] if alias else [])
    assert root["diagnostic_kind"] is None
    assert root["oracle"] == root["planned"] == oracle and root["plan_matches"] is True
    if root["source"] == "collect":
        assert root["actual"] == oracle
        assert root["actual_matches"] is root["plan_actual_matches"] is True
    (over,) = root["inputs"]
    assert over["family"] == "window" and over["operation"] == "over"
    assert over["diagnostic_kind"] is None and over["oracle"] == oracle
    return over


@pytest.mark.parametrize(
    "make_window",
    [
        lambda x: x.rolling(pl.row_index(), period="3i"),
        lambda x: x.over(pl.col("g") + 1),
        lambda x: x.over("g", order_by=-pl.col("g")),
        lambda x: x.over(pl.lit(1)),
        lambda x: x.drop_nulls().over("g", mapping_strategy="join"),
        lambda x: x.over("g").over("g"),
    ],
    ids=["rolling", "partition", "order", "literal", "variable_shape", "nested_over"],
)
def test_select_declines_other_window_operands(shadow_report, make_window):
    q = pl.LazyFrame({"g": [1, 2, 1], "x": [4, 7, None]})
    q.select(make_window(pl.col("x")).first().alias("out")).collect_schema()
    (root,) = shadow_report()["schema_records"]
    _assert_opaque_child(root)


@pytest.mark.parametrize("scope", ["sibling", "with_columns", "wrapped", "group_by"])
def test_over_exception_does_not_follow_first_into_other_scopes(shadow_report, scope):
    q = pl.LazyFrame({"g": [1, 2, 1], "x": [4, 7, 9]})
    expr = pl.col("x").over("g").first()
    if scope == "sibling":
        q = q.select(expr.alias("out"), "g")
    elif scope == "with_columns":
        q = q.with_columns(out=expr)
    elif scope == "wrapped":
        q = q.select(out=expr.cast(pl.Int16))
    else:
        q = q.group_by("g").agg(expr.alias("out"))
    q.collect_schema()
    records = shadow_report()["schema_records"]
    if scope == "group_by":
        assert records == []
    else:
        (root,) = records
        if scope == "wrapped":
            (root,) = root["inputs"]
        _assert_opaque_child(root)


def _assert_opaque_child(root):
    assert root["operation"] == "agg.first"
    assert root["oracle"] is None and root["diagnostic_kind"] == "Unsupported"
    assert root["inputs"] == [{"unavailable": "opaque expression"}]
