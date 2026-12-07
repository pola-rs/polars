import polars as pl
import pytest
from check_shadow_eval import assert_typed
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def test_empty_column_in_list_body_binds_element_not_frame_column(shadow_report):
    frame = pl.LazyFrame({"xs": [[1, 2], []], "": ["outer", "x"]})
    xs = pl.col("xs").list
    q = frame.select(
        values=xs.agg(pl.col("")),
        first=xs.agg(pl.col("").first()),
    )
    assert q.collect_schema() == {"values": pl.List(pl.Int64), "first": pl.Int64}
    assert q.collect().rows() == [([1, 2], 1), ([], None)]
    for lane in ("records", "schema_records"):
        values, first = shadow_report()[lane]
        assert_typed(values, "List(Int64)")
        assert_typed(first, "Int64")
        element = {"binding": "element", "column": "", "dtype": "Int64"}
        assert values["inputs"][1] == element
        assert first["inputs"][1]["inputs"] == [element]


def test_empty_column_in_struct_body_does_not_capture_through_element_scope(
    shadow_report,
):
    frame = pl.LazyFrame({"xs": [[{"x": 4}, {"x": 5}]], "": ["outer"]})
    q = frame.select(pl.col("xs").list.eval(pl.element().struct.eval(v=pl.col(""))))
    dtype = pl.List(pl.Struct({"v": pl.Struct({"x": pl.Int64})}))
    assert q.collect_schema() == {"xs": dtype}
    assert q.collect()["xs"].to_list() == [[{"v": {"x": 4}}, {"v": {"x": 5}}]]
    for lane in ("records", "schema_records"):
        (record,) = shadow_report()[lane]
        assert record["diagnostic_kind"] == "Unsupported"
        assert record["oracle"] is None


def test_struct_in_array_does_not_treat_frame_column_as_element_field(shadow_report):
    frame = pl.LazyFrame(
        {"xs": [[{"x": 4}, {"x": 5}]], "x": ["outer"]},
        schema={"xs": pl.Array(pl.Struct({"x": pl.Int64}), 2), "x": pl.String},
    )
    q = frame.select(
        pl.col("xs").arr.eval(pl.col("").struct.with_fields(x=pl.col("x")))
    )
    assert q.collect_schema() == {"xs": pl.Array(pl.Struct({"x": pl.String}), 2)}
    assert q.collect()["xs"].to_list() == [[{"x": "outer"}, {"x": "outer"}]]
    for lane in ("records", "schema_records"):
        (record,) = shadow_report()[lane]
        assert record["inputs"][1]["inputs"][0] == {
            "binding": "element",
            "column": "",
            "dtype": {"Struct": [["x", "Int64"]]},
        }
        assert record["diagnostic_kind"] == "Unsupported"
        assert record["oracle"] is None


def test_direct_struct_with_empty_column_name_keeps_frame_binding(shadow_report):
    frame = pl.LazyFrame(
        {"": [{"x": 4}, None], "s": [{"x": 5}, {"x": 6}], "v": ["a", "b"]}
    )
    q = frame.select(
        empty_source=pl.col("").struct.eval(pl.col("v")),
        empty_capture=pl.col("s").struct.eval(copy=pl.col("")),
    )
    assert q.collect_schema() == {
        "empty_source": pl.Struct({"v": pl.String}),
        "empty_capture": pl.Struct({"copy": pl.Struct({"x": pl.Int64})}),
    }
    assert q.collect().rows() == [
        ({"v": "a"}, {"copy": {"x": 4}}),
        (None, {"copy": None}),
    ]
    for lane in ("records", "schema_records"):
        source, capture = shadow_report()[lane]
        assert_typed(source, {"Struct": [["v", "String"]]})
        assert source["inputs"][0] == {
            "column": "",
            "dtype": {"Struct": [["x", "Int64"]]},
        }
        assert source["inputs"][1] == {
            "binding": "frame_column",
            "column": "v",
            "dtype": "String",
        }
        assert_typed(capture, {"Struct": [["copy", {"Struct": [["x", "Int64"]]}]]})
        assert capture["inputs"][1] == {
            "binding": "frame_column",
            "column": "",
            "dtype": {"Struct": [["x", "Int64"]]},
            "aliases": ["copy"],
        }


def test_struct_capture_is_unproven_with_physical_element_marker(shadow_report):
    frame = pl.LazyFrame({"s": [{"x": 4}], "": [[1, 2]], "__PL_ELEMENT": [[3, 4]]})
    capture = frame.select(pl.col("s").struct.eval(copy=pl.col("")))
    assert capture.collect_schema() == {"s": pl.Struct({"copy": pl.List(pl.Int64)})}
    payload = frame.select(out=pl.col("").list.agg(pl.element()))
    assert payload.collect_schema() == {"out": pl.List(pl.Int64)}
    with pytest.raises(
        pl.exceptions.InvalidOperationError, match="`element` is not allowed"
    ):
        payload.collect()
    report = shadow_report()
    captured, receiver = report["schema_records"]
    (failed,) = report["records"]
    for record in (captured, receiver, failed):
        assert record["diagnostic_kind"] == "Unsupported"
        assert record["oracle"] is None
