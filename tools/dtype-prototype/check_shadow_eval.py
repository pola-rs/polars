import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def assert_typed(record, dtype):
    assert record["diagnostic_kind"] is None
    assert record["oracle"] == record["planned"] == dtype
    assert record["plan_matches"] is True
    if record["source"] == "collect":
        assert record["actual"] == dtype
        assert record["actual_matches"] is True


def test_list_binding_and_scalar_vs_row_aggregation(shadow_report):
    frame = pl.LazyFrame({"xs": [[7, None], [], None]}, schema={"xs": pl.List(pl.Int8)})
    xs = pl.col("xs").list
    q = frame.select(
        xs.eval(pl.element().cast(pl.Int16)),
        first=xs.agg(pl.element().first()),
        rows=xs.agg(pl.element()),
    )
    assert q.collect_schema() == {
        "xs": pl.List(pl.Int16),
        "first": pl.Int8,
        "rows": pl.List(pl.Int8),
    }
    assert q.collect().rows() == [
        ([7, None], 7, [7, None]),
        ([], None, []),
        (None, None, None),
    ]
    for key in ("schema_records", "records"):
        casted, first, rows = shadow_report()[key]
        assert casted["operation"] == "list.eval" and casted["output"] == "xs"
        assert first["operation"] == rows["operation"] == "list.agg"
        assert_typed(casted, "List(Int16)")
        assert_typed(first, "Int8")
        assert_typed(rows, "List(Int8)")
        body = casted["inputs"][1]
        assert body["operation"] == "cast"
        assert body["inputs"] == [{"binding": "element", "dtype": "Int8"}]
        assert rows["inputs"][1] == {"binding": "element", "dtype": "Int8"}


def test_array_eval_retains_width_or_uses_list_and_agg_can_be_scalar(shadow_report):
    frame = pl.LazyFrame({"xs": [[2, 5], None]}, schema={"xs": pl.Array(pl.Int8, 2)})
    xs = pl.col("xs").arr
    q = frame.select(
        fixed=xs.eval(pl.element().cast(pl.Int16)),
        variable=xs.eval(pl.element().first(), as_list=True),
        first=xs.agg(pl.element().first()),
    )
    assert q.collect_schema() == {
        "fixed": pl.Array(pl.Int16, 2),
        "variable": pl.List(pl.Int8),
        "first": pl.Int8,
    }
    assert q.collect().rows() == [([2, 5], [2], 2), (None, None, None)]
    for key in ("schema_records", "records"):
        fixed, variable, first = shadow_report()[key]
        assert fixed["operation"] == variable["operation"] == "array.eval"
        assert fixed["parameters"] == {"as_list": False}
        assert variable["parameters"] == {"as_list": True}
        assert first["operation"] == "array.agg"
        assert_typed(fixed, {"Array": ["Int16", 2]})
        assert_typed(variable, "List(Int8)")
        assert_typed(first, "Int8")


def test_array_eval_rejects_non_length_preserving_fixed_width_body(shadow_report):
    frame = pl.LazyFrame({"xs": [[2, 5]]}, schema={"xs": pl.Array(pl.Int8, 2)})
    q = frame.select(pl.col("xs").arr.eval(pl.element().first()))
    with pytest.raises(pl.exceptions.InvalidOperationError, match="as_list"):
        q.collect_schema()
    (record,) = shadow_report()["schema_records"]
    assert record["diagnostic_kind"] == "Invalid"
    assert record["oracle"] is None and record["planned"] is None


def test_struct_eval_and_with_fields_use_original_lexical_fields(shadow_report):
    frame = pl.LazyFrame(
        {"s": [{"x": 4, "label": "in-scope"}, None], "x": ["frame", "other"]},
        schema={"s": pl.Struct({"x": pl.Int8, "label": pl.String}), "x": pl.String},
    )
    s = pl.col("s").struct
    q = frame.select(
        selected=s.eval(pl.field("label").alias("name"), pl.field("x").cast(pl.Int16)),
        extended=s.with_fields(
            x=pl.field("x").cast(pl.Int32), copy=pl.field("x").cast(pl.Int64)
        ),
    )
    assert q.collect_schema() == {
        "selected": pl.Struct({"name": pl.String, "x": pl.Int16}),
        "extended": pl.Struct({"x": pl.Int32, "label": pl.String, "copy": pl.Int64}),
    }
    assert q.collect().rows() == [
        ({"name": "in-scope", "x": 4}, {"x": 4, "label": "in-scope", "copy": 4}),
        (None, None),
    ]
    for key in ("schema_records", "records"):
        selected, extended = shadow_report()[key]
        assert selected["operation"] == "struct.eval"
        assert extended["operation"] == "struct.with_fields"
        assert_typed(selected, {"Struct": [["name", "String"], ["x", "Int16"]]})
        assert_typed(
            extended,
            {"Struct": [["x", "Int32"], ["label", "String"], ["copy", "Int64"]]},
        )
        first, second = extended["inputs"][1:]
        assert first["aliases"] == ["x"] and second["aliases"] == ["copy"]
        binding = {"binding": "field", "field": "x", "dtype": "Int8"}
        assert first["inputs"] == second["inputs"] == [binding]


def test_struct_eval_rejects_missing_bound_field(shadow_report):
    frame = pl.LazyFrame({"s": [{"x": 4}], "missing": [1]})
    q = frame.select(pl.col("s").struct.eval(pl.field("missing")))
    with pytest.raises(
        pl.exceptions.InvalidOperationError, match="does not exist on struct"
    ):
        q.collect_schema()
    (record,) = shadow_report()["schema_records"]
    assert record["diagnostic_kind"] == "Invalid"
    assert record["oracle"] is None and record["planned"] is None
    assert record["inputs"][1]["field"] == "missing"


def test_scoped_bindings_do_not_expand_multiple_struct_fields(
    shadow_report,
):
    frame = pl.LazyFrame(
        {
            "xs": [[1, 2]],
            "nested": [[[3, 4], [5]]],
            "outer": [10],
            "s": [{"x": 1, "y": 2}],
        }
    )
    q = frame.select(
        nested=pl.col("nested").list.eval(pl.element().list.eval(pl.element())),
        captured=pl.col("xs").list.eval(pl.element() + pl.col("outer")),
        multiple=pl.col("s").struct.eval(pl.field(["y", "x"])),
        captured_struct=pl.col("s").struct.eval(pl.col("outer")),
    )
    assert q.collect_schema() == {
        "nested": pl.List(pl.List(pl.Int64)),
        "captured": pl.List(pl.Int64),
        "multiple": pl.Struct({"y": pl.Int64, "x": pl.Int64}),
        "captured_struct": pl.Struct({"outer": pl.Int64}),
    }
    assert q.collect().rows() == [
        ([[3, 4], [5]], [11, 12], {"y": 2, "x": 1}, {"outer": 10})
    ]
    for key in ("schema_records", "records"):
        records = shadow_report()[key]
        assert [r["output"] for r in records] == [
            "nested",
            "captured",
            "multiple",
            "captured_struct",
        ]
        assert_typed(records[0], {"List": "List(Int64)"})
        assert_typed(records[1], "List(Int64)")
        multiple = records[2]
        assert multiple["diagnostic_kind"] == "Unsupported"
        assert (
            multiple["oracle"] is None
            and multiple["planned"] is None
            and multiple["actual"] is None
        )
        assert_typed(records[3], {"Struct": [["outer", "Int64"]]})
        assert records[1]["inputs"][1]["inputs"][1] == {
            "binding": "row_column",
            "column": "outer",
            "dtype": "Int64",
        }
        assert records[2]["inputs"][1] == {
            "unavailable": "field binding requires a single name in struct scope",
        }


def test_cumulative_eval_binds_its_direct_column(shadow_report):
    q = pl.LazyFrame({"x": [2, 3]}).select(
        pl.col("x").cumulative_eval(pl.element().last())
    )
    assert q.collect_schema() == {"x": pl.Int64}
    assert q.collect()["x"].to_list() == [2, 3]
    (record,) = shadow_report()["records"]
    assert record["operation"] == "cumulative_eval"
    assert record["parameters"] == {"min_samples": 1}
    assert_typed(record, "Int64")
