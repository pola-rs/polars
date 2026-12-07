import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def _assert_list_body(record, variant, operation, element_dtype):
    assert record["source_path"] == f"Expr.Eval.{variant}"
    assert record["diagnostic_kind"] is None
    expected = f"List({element_dtype})"
    assert record["oracle"] == record["planned"] == expected
    assert record["plan_matches"] is True
    body = record["inputs"][1]
    assert body["operation"] == operation
    assert body["oracle"] == element_dtype
    if record["source"] == "collect":
        assert record["actual"] == expected
        assert record["actual_matches"] is True


def test_list_eval_admits_typed_bodies_of_variable_length(shadow_report):
    frame = pl.LazyFrame(
        {"x": [[4, 1, 4, 2, 7], [1, 1], [], None]},
        schema={"x": pl.List(pl.Int16)},
    )
    element = pl.element()
    xs = pl.col("x").list
    q = frame.select(
        unique=xs.eval(element.unique(maintain_order=True)),
        filtered=xs.eval(element.filter(element > pl.lit(2, dtype=pl.Int16))),
    )
    expected = {"unique": pl.List(pl.Int16), "filtered": pl.List(pl.Int16)}
    assert q.collect_schema() == expected
    out = q.collect()
    assert out.schema == expected
    assert out.rows() == [
        ([4, 1, 2, 7], [4, 4, 7]),
        ([1], []),
        ([], []),
        (None, None),
    ]
    for key in ("schema_records", "records"):
        unique, filtered = shadow_report()[key]
        _assert_list_body(unique, "List", "unique", "Int16")
        _assert_list_body(filtered, "List", "filter", "Int16")
        assert unique["inputs"][1]["inputs"] == [
            {"binding": "element", "dtype": "Int16"}
        ]
        assert filtered["inputs"][1]["inputs"][1]["oracle"] == "Boolean"


def test_array_eval_as_list_preserves_body_dtype_without_preserving_width(
    shadow_report,
):
    frame = pl.LazyFrame(
        {"x": [[4, 1, 4], None, [2, 2, 5]]}, schema={"x": pl.Array(pl.Int8, 3)}
    )
    body = pl.element().unique(maintain_order=True).cast(pl.Int16)
    q = frame.select(pl.col("x").arr.eval(body, as_list=True))
    assert q.collect_schema() == {"x": pl.List(pl.Int16)}
    out = q.collect()
    assert out.schema == {"x": pl.List(pl.Int16)}
    assert out["x"].to_list() == [[4, 1], None, [2, 5]]
    for key in ("schema_records", "records"):
        (r,) = shadow_report()[key]
        _assert_list_body(r, "Array", "cast", "Int16")
        assert r["parameters"] == {"as_list": True}
        assert r["inputs"][0] == {"column": "x", "dtype": {"Array": ["Int8", 3]}}
        unique = r["inputs"][1]["inputs"][0]
        assert unique["operation"] == "unique" and unique["oracle"] == "Int8"


def test_variable_list_packaging_does_not_infer_an_agg_shape(shadow_report):
    body = pl.element().mode()
    xs = pl.col("x").list
    q = pl.LazyFrame({"x": [[2, 2, 4], [3, 5]]}).select(
        evaluated=xs.eval(body), aggregated=xs.agg(body)
    )
    expected = {"evaluated": pl.List(pl.Int64), "aggregated": pl.List(pl.Int64)}
    assert q.collect_schema() == expected
    out = q.collect()
    assert out.schema == expected
    for column in expected:
        singleton, tied = out[column].to_list()
        assert singleton == [2]
        assert sorted(tied) == [3, 5]
    for key in ("schema_records", "records"):
        evaluated, aggregated = shadow_report()[key]
        _assert_list_body(evaluated, "List", "mode", "Int64")
        assert aggregated["source_path"] == "Expr.Eval.ListAgg"
        assert aggregated["diagnostic_kind"] == "Unsupported"
        assert aggregated["oracle"] is None


def test_fixed_array_does_not_admit_variable_filter_body(shadow_report):
    frame = pl.LazyFrame({"x": [[1, 3]]}, schema={"x": pl.Array(pl.Int8, 2)})
    element = pl.element()
    body = element.filter(element > pl.lit(2, dtype=pl.Int8))
    q = frame.select(pl.col("x").arr.eval(body))
    with pytest.raises(pl.exceptions.InvalidOperationError, match="as_list"):
        q.collect_schema()
    (r,) = shadow_report()["schema_records"]
    assert r["source_path"] == "Expr.Eval.Array"
    assert r["parameters"] == {"as_list": False}
    assert r["oracle"] is None and r["planned"] is None


def test_list_eval_does_not_bind_struct_field_selector_as_one_output(shadow_report):
    inner = pl.Struct({"a": pl.Int8, "b": pl.String})
    frame = pl.LazyFrame(
        {"x": [[{"a": 1, "b": "label"}]]}, schema={"x": pl.List(inner)}
    )
    # Native expansion produces two Eval roots named after the same list column.
    q = frame.select(pl.col("x").list.eval(pl.element().struct.field("a", "b")))
    with pytest.raises(pl.exceptions.DuplicateError, match="x"):
        q.collect_schema()
    (r,) = shadow_report()["schema_records"]
    assert r["source_path"] == "Expr.Eval.List"
    assert r["diagnostic_kind"] == "Unsupported"
    assert r["oracle"] is None and r["planned"] is None
    assert r.get("expansion_index") is None


def test_declared_callback_dtype_is_not_an_independent_list_body_dtype(shadow_report):
    frame = pl.LazyFrame({"x": [[1, 2]]})

    def must_not_run(_):
        pytest.fail("schema observation must not execute a callback")

    body = pl.element().map_batches(must_not_run, return_dtype=pl.Int16)
    q = frame.select(pl.col("x").list.eval(body))
    assert q.collect_schema() == {"x": pl.List(pl.Int16)}
    (r,) = shadow_report()["schema_records"]
    assert r["source_path"] == "Expr.Eval.List"
    assert r["diagnostic_kind"] == "Unsupported"
    assert r["oracle"] is None and r["planned"] is None
