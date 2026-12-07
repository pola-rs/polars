import polars as pl
import pytest
from check_shadow_eval import assert_typed
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def test_nested_list_bodies_rebind_element_but_not_siblings(shadow_report):
    element = pl.element()
    item = pl.Struct({"items": pl.List(pl.Int8), "bias": pl.Int16})
    frame = pl.LazyFrame(
        {
            "a": [
                [{"items": [3, 4], "bias": 7}, {"items": [], "bias": 10}],
                [{"items": [4, 9], "bias": -1}, None],
                None,
            ],
            "cut": [3, 8, 2],
        },
        schema={"a": pl.Array(item, 2), "cut": pl.Int8},
    )
    a = pl.col("a").arr
    items = element.struct.field("items")
    q = frame.select(
        chosen=a.eval(items.list.eval(element.filter(element > pl.col("cut")))),
        combined=a.eval(
            items.list.agg(element.cast(pl.Int16).first())
            + element.struct.field("bias")
        ),
    )
    assert q.collect_schema() == {
        "chosen": pl.Array(pl.List(pl.Int8), 2),
        "combined": pl.Array(pl.Int16, 2),
    }
    assert q.collect().rows() == [
        ([[4], []], [10, None]),
        ([[9], None], [3, None]),
        (None, None),
    ]
    report = shadow_report()
    for lane in ("records", "schema_records"):
        chosen, combined = report[lane]
        assert_typed(chosen, {"Array": ["List(Int8)", 2]})
        assert_typed(combined, {"Array": ["Int16", 2]})
        inner = chosen["inputs"][1]
        assert inner["operation"] == "list.eval"
        filter_input, pred = inner["inputs"][1]["inputs"]
        assert filter_input == {"binding": "element", "dtype": "Int8"}
        assert pred["inputs"] == [
            filter_input,
            {"binding": "row_column", "column": "cut", "dtype": "Int8"},
        ]
        agg, sibling = combined["inputs"][1]["inputs"]
        assert agg["oracle"] == "Int16"
        assert sibling["inputs"] == inner["inputs"][0]["inputs"]
        assert sibling["inputs"][0]["dtype"] == {
            "Struct": [["items", "List(Int8)"], ["bias", "Int16"]]
        }


def test_inner_array_filter_cannot_inherit_outer_variable_width(shadow_report):
    e = pl.element()
    frame = pl.LazyFrame(
        {"x": [[[0, 2], [5, 1]], None]}, schema={"x": pl.List(pl.Array(pl.Int8, 2))}
    )
    body = e.filter(e > pl.lit(1, dtype=pl.Int8))
    xs = pl.col("x").list
    with pytest.raises(pl.exceptions.InvalidOperationError, match="as_list"):
        frame.select(xs.eval(e.arr.eval(body))).collect_schema()
    q = frame.select(xs.eval(e.arr.eval(body, as_list=True)))
    assert q.collect()["x"].to_list() == [[[2], [5]], None]
    report = shadow_report()
    (rejected,) = report["schema_records"]
    assert rejected["diagnostic_kind"] == "Invalid"
    assert rejected["oracle"] is None and rejected["planned"] is None
    (returned,) = report["records"]
    assert_typed(returned, {"List": "List(Int8)"})
    assert returned["inputs"][1]["parameters"] == {"as_list": True}


def test_filtered_sequence_does_not_acquire_width_from_a_sibling(shadow_report):
    a = pl.col("a").arr
    e = pl.element()
    frame = pl.LazyFrame({"a": [[1, 2]]}, schema={"a": pl.Array(pl.Int8, 2)})
    filtered = e.filter(e > pl.lit(0, dtype=pl.Int8))
    for body in (e + filtered, filtered + e):
        with pytest.raises(pl.exceptions.InvalidOperationError, match="as_list"):
            frame.select(a.eval(body)).collect_schema()
    # One row happens to retain every value. This does not make the filter length-preserving.
    q = frame.select(values=a.agg(filtered), last=a.agg(filtered.last()))
    assert q.collect().rows() == [([1, 2], 2)]
    report = shadow_report()
    for rejected in report["schema_records"]:
        assert rejected["diagnostic_kind"] == "Invalid" and rejected["oracle"] is None
    values, last = report["records"]
    assert_typed(values, "List(Int8)")
    assert_typed(last, "Int8")


def test_nested_capture_does_not_execute_callback_to_find_dtype(shadow_report):
    def must_not_run(_):
        pytest.fail("checking a nested body must not execute a callback")

    e = pl.element()
    frame = pl.LazyFrame({"x": [[[1]]]})
    q = frame.select(
        pl.col("x").list.eval(
            e.list.eval(e.map_batches(must_not_run, return_dtype=pl.Int16))
        )
    )
    assert q.collect_schema() == {"x": pl.List(pl.List(pl.Int16))}
    (r,) = shadow_report()["schema_records"]
    assert r["diagnostic_kind"] == "Unsupported" and r["oracle"] is None


def test_contextual_float_uses_bound_element_and_field_dtypes(shadow_report):
    a = pl.col("a").arr
    e = pl.element()
    v = pl.field("v")
    frame = pl.LazyFrame(
        {"a": [[2, None], [0, 3]], "s": [{"v": 2}, {"v": 3}]},
        schema={"a": pl.Array(pl.Float32, 2), "s": pl.Struct({"v": pl.Float32})},
    )
    q = frame.select(
        scaled=a.eval(1.5 - e),
        mask=a.eval((e + 1.5) > pl.lit(2, dtype=pl.Float32)),
        fields=pl.col("s").struct.eval(
            (v * 1.5).alias("scaled"), (v < 2.5).alias("under")
        ),
        inexact=a.eval(e + 0.1),
    )
    out = q.collect()
    assert out["scaled"].to_list() == [[-0.5, None], [1.5, -1.5]]
    assert out["mask"].to_list() == [[True, None], [False, True]]
    assert out["fields"].to_list() == [
        {"scaled": 3.0, "under": True},
        {"scaled": 4.5, "under": False},
    ]
    scaled, mask, fields, inexact = shadow_report()["records"]
    assert_typed(scaled, {"Array": ["Float32", 2]})
    assert_typed(mask, {"Array": ["Boolean", 2]})
    assert_typed(fields, {"Struct": [["scaled", "Float32"], ["under", "Boolean"]]})
    assert scaled["inputs"][1]["inputs"] == [
        {"float": "1.5"},
        {"binding": "element", "dtype": "Float32"},
    ]
    assert fields["inputs"][2]["inputs"] == [
        {"binding": "field", "field": "v", "dtype": "Float32"},
        {"float": "2.5"},
    ]
    assert inexact["diagnostic_kind"] == "Unsupported" and inexact["oracle"] is None


def test_frame_column_and_struct_field_with_same_name_do_not_alias(shadow_report):
    f = pl.LazyFrame(
        {"s": [{"v": 4}, None, {"v": 2}], "v": ["a", "b", "c"]},
        schema={"s": pl.Struct({"v": pl.Int16}), "v": pl.String},
    )
    q = f.select(pl.col("s").struct.with_fields(v=pl.col("v"), original=pl.field("v")))
    assert q.collect()["s"].to_list() == [
        {"v": "a", "original": 4},
        None,
        {"v": "c", "original": 2},
    ]
    derived = f.select(pl.col("s").first().struct.eval(pl.col("v")))
    assert derived.collect_schema() == {"s": pl.Struct({"v": pl.String})}
    report = shadow_report()
    (r,) = report["records"]
    assert_typed(r, {"Struct": [["v", "String"], ["original", "Int16"]]})
    col, field = r["inputs"][1:]
    assert col["binding"] == "frame_column" and col["dtype"] == "String"
    assert field["binding"] == "field" and field["dtype"] == "Int16"
    (r,) = report["schema_records"]
    assert r["diagnostic_kind"] == "Unsupported" and r["oracle"] is None


def test_element_can_supply_a_struct_with_its_own_field_scope(shadow_report):
    inner = pl.Struct({"x": pl.Int8})
    e = pl.element()
    f = pl.LazyFrame(
        {"a": [[{"x": 4}, None]], "x": ["frame"]},
        schema={"a": pl.Array(inner, 2), "x": pl.String},
    )
    q = f.select(pl.col("a").arr.eval(e.struct.eval(pl.field("x").cast(pl.Int16))))
    assert q.collect()["a"].to_list() == [[{"x": 4}, None]]
    (r,) = shadow_report()["records"]
    assert_typed(r, {"Array": [{"Struct": [["x", "Int16"]]}, 2]})
    receiver, field = r["inputs"][1]["inputs"]
    assert receiver == {"binding": "element", "dtype": {"Struct": [["x", "Int8"]]}}
    assert field["inputs"] == [{"binding": "field", "field": "x", "dtype": "Int8"}]
