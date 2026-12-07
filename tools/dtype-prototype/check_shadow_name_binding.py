import polars as pl
import polars.selectors as cs
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def test_explicit_names_in_wide_frame_keep_request_order(shadow_report):
    q = pl.LazyFrame({f"x{i}": [i] for i in range(40)}).select(
        cs.by_name("x39", "x0").sum()
    )
    assert q.collect_schema().names() == ["x39", "x0"]
    assert q.collect().row(0) == (39, 0)
    for key in ("schema_records", "records"):
        records = shadow_report()[key]
        assert [r["output"] for r in records] == ["x39", "x0"]
        for i, r in enumerate(records):
            assert r["source_path"] == "Expr.Agg.Sum"
            assert (r["root_index"], r["root_count"], r["expansion_index"]) == (0, 1, i)
            assert r["oracle"] == r["planned"] == "Int64"
            if key == "records":
                assert r["actual"] == "Int64"
                assert r["actual_matches"] is True


@pytest.mark.parametrize(("depth", "expanded"), [(8, True), (9, False)])
def test_name_binding_preserves_metadata_depth_limit(shadow_report, depth, expanded):
    dtype = pl.Int8
    for _ in range(depth):
        dtype = pl.List(dtype)
    q = pl.LazyFrame({"x": [None]}, schema={"x": dtype}).select(pl.all().is_null())
    assert q.collect_schema() == {"x": pl.Boolean}
    assert q.collect()["x"].to_list() == [True]
    for key in ("schema_records", "records"):
        (r,) = shadow_report()[key]
        assert r["source_path"] == "Expr.Function.Boolean.IsNull"
        assert r.get("expansion_index") == (0 if expanded else None)
        assert r["oracle"] == ("Boolean" if expanded else None)


def test_dtype_selector_is_not_admitted_by_name_binding(shadow_report):
    q = pl.LazyFrame({"x": [1], "s": ["s"]}).select(cs.integer().sum())
    assert q.collect_schema() == {"x": pl.Int64}
    assert q.collect()["x"].to_list() == [1]
    for key in ("schema_records", "records"):
        (r,) = shadow_report()[key]
        assert r["source_path"] == "Expr.Agg.Sum"
        assert r.get("expansion_index") is None
        assert r["oracle"] is None


@pytest.mark.parametrize(
    "names", [["b"], ["b", "a"]], ids=["fits", "repeated-receiver-over-budget"]
)
def test_struct_receiver_budget_counts_every_expanded_output(shadow_report, names):
    # One receiver fits twice but not three times in 16 KiB.
    q = pl.LazyFrame({"s": [{"a": 1, "b": 2, "x" * 6000: 0}]}).select(
        pl.col("s").struct.field(names)
    )
    order = [name for name in ("a", "b") if name in names]
    assert q.collect_schema().names() == order
    assert q.collect().row(0) == tuple({"a": 1, "b": 2}[name] for name in order)
    for key in ("schema_records", "records"):
        records = shadow_report()[key]
        if len(names) == 1:
            (r,) = records
            assert r["source_path"] == "Expr.Function.StructExpr.SelectFields"
            assert r["parameters"] == {"selector": "by_name", "field": "b"}
            assert (r["root_index"], r["root_count"], r["expansion_index"]) == (0, 1, 0)
            assert r["oracle"] == r["planned"] == "Int64"
        else:
            assert not records


def test_struct_receiver_metadata_checks_unselected_nested_extension(shadow_report):
    extension = pl.Extension("dtype-shadow.d33", pl.Int8)
    dtype = pl.Struct({"a": pl.Int16, "hidden": pl.List(extension)})
    frame = pl.LazyFrame({"s": [None]}, schema={"s": dtype})
    q = frame.select(pl.col("s").struct.field(["a"]))
    assert q.collect_schema() == {"a": pl.Int16}
    assert q.collect()["a"].to_list() == [None]
    report = shadow_report()
    assert not report["schema_records"] and not report["records"]


def test_scoped_name_complement_can_select_zero_outputs(shadow_report):
    q = pl.LazyFrame({"key": [1]}).select(
        (~cs.by_name("key")).list.agg(pl.element().first()).name.prefix("p_")
    )
    assert q.collect_schema() == {}
    assert q.collect().width == 0
    report = shadow_report()
    assert not report["schema_records"] and not report["records"]


@pytest.mark.parametrize("reserved", ["__PL_ELEMENT", "__PL_STRUCTFIELDS"])
def test_scoped_name_complement_does_not_bind_reserved_names(shadow_report, reserved):
    q = pl.LazyFrame({reserved: [[2]], "x": [[3]]}).select(
        (~cs.by_name(reserved)).list.agg(pl.element().first()).name.prefix("p_")
    )
    with pytest.raises(pl.exceptions.ColumnNotFoundError, match=reserved):
        q.collect_schema()
    (r,) = shadow_report()["schema_records"]
    assert r["source_path"] == "Expr.Eval.ListAgg"
    assert r.get("expansion_index") is None
    assert r["oracle"] is None


def test_scoped_name_complement_declines_callback_sibling(shadow_report):
    frame = pl.LazyFrame({"key": [1], "x": [[2]], "y": [[3]]})
    q = frame.select(
        pl.col("key").name.map(lambda name: f"renamed_{name}"),
        (~cs.by_name("key")).list.agg(pl.element().first()).name.prefix("p_"),
    )
    assert q.collect_schema().names() == ["renamed_key", "p_x", "p_y"]
    assert q.collect().row(0) == (1, 2, 3)
    for key in ("schema_records", "records"):
        (r,) = shadow_report()[key]
        assert r["source_path"] == "Expr.Eval.ListAgg"
        assert r.get("expansion_index") is None
        assert r["oracle"] is None
