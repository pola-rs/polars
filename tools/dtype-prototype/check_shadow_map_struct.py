import json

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


def test_map_projections_preserve_nested_domain_and_null_rows(shadow_report):
    domain = pl.Enum(["low", "high"])
    value = pl.Struct({"tag": domain, "codes": pl.List(pl.Int16)})
    item = {"tag": "high", "codes": [3, 5]}
    lf = pl.LazyFrame(
        {"m": [{"k": item}, {}, None]}, schema={"m": pl.Map(pl.String, value)}
    )
    m = pl.col("m").map
    q = lf.select(entries=m.entries(), keys=m.keys(), values=m.values(), size=m.len())
    expected = {
        "entries": pl.List(pl.Struct({"key": pl.String, "value": value})),
        "keys": pl.List(pl.String),
        "values": pl.List(value),
        "size": pl.get_index_type(),
    }
    assert q.collect_schema() == expected
    result = q.collect()
    assert result.schema == expected
    assert result.to_dict(as_series=False) == {
        "entries": [[{"key": "k", "value": item}], [], None],
        "keys": [["k"], [], None],
        "values": [[item], [], None],
        "size": [1, 0, None],
    }
    value_report = {
        "Struct": [["tag", {"Enum": ["low", "high"]}], ["codes", "List(Int16)"]]
    }
    report = shadow_report()
    for records in (report["schema_records"], report["records"]):
        entries, keys, values, size = records
        assert_typed(
            entries, {"List": {"Struct": [["key", "String"], ["value", value_report]]}}
        )
        assert_typed(keys, {"List": "String"})
        assert_typed(values, {"List": value_report})
        assert_typed(size, str(pl.get_index_type()))


def test_map_get_and_contains_distinguish_misses_and_null_values(shadow_report):
    lf = pl.LazyFrame(
        {
            "m": [{7: [3]}, {7: None}, {7: [3]}, {}, None],
            "needle": [7, 7, 263, 7, 7],
        },
        schema={"m": pl.Map(pl.Int8, pl.List(pl.Int16)), "needle": pl.Int64},
    )
    m = pl.col("m").map
    q = lf.select(found=m.contains_key(pl.col("needle")), value=m.get(pl.col("needle")))
    assert q.collect_schema() == {"found": pl.Boolean, "value": pl.List(pl.Int16)}
    assert q.collect().to_dict(as_series=False) == {
        "found": [True, True, False, False, None],
        "value": [[3], None, None, None, None],
    }
    for key in ("schema_records", "records"):
        found, value = shadow_report()[key]
        assert found["operation"] == "map.contains_key"
        assert value["operation"] == "map.get"
        assert_typed(found, "Boolean")
        assert_typed(value, "List(Int16)")


def test_map_get_does_not_inherit_the_contains_key_domain(shadow_report):
    domain = pl.Enum(["second", "first"])
    lf = pl.LazyFrame(
        {"m": [{"first": 5}, {"first": 5}], "key": ["first", "second"]},
        schema={"m": pl.Map(domain, pl.Int8), "key": domain},
    )
    m = pl.col("m").map
    q = lf.select(has=m.contains_key(pl.col("key")), value=m.get(pl.col("key")))
    assert q.collect_schema() == {"has": pl.Boolean, "value": pl.Int8}
    assert q.collect().rows() == [(True, 5), (False, None)]
    for key in ("schema_records", "records"):
        has, value = shadow_report()[key]
        assert_typed(has, "Boolean")
        assert has["inputs"][1] == {
            "column": "key",
            "dtype": {"Enum": ["second", "first"]},
        }
        assert value["diagnostic_kind"] == "Unsupported"
        assert value["oracle"] is None
        assert value["plan_matches"] is None and value["actual_matches"] is None


def test_map_contains_rejects_different_enum_domains(shadow_report):
    lf = pl.LazyFrame(
        {"m": [{"first": 5}], "key": ["first"]},
        schema={
            "m": pl.Map(pl.Enum(["second", "first"]), pl.Int8),
            "key": pl.Enum(["first", "second"]),
        },
    )
    q = lf.select(pl.col("m").map.contains_key(pl.col("key")))
    with pytest.raises(pl.exceptions.InvalidOperationError, match="cannot look up"):
        q.collect_schema()
    (record,) = shadow_report()["schema_records"]
    assert record["diagnostic_kind"] == "Invalid"
    assert record["planned"] is None


def test_struct_order_names_and_aliases(shadow_report):
    lf = pl.LazyFrame(
        {"s": [{"count": 2, "label": "yes"}, None]},
        schema={"s": pl.Struct({"count": pl.Int16, "label": pl.String})},
    )
    s = pl.col("s")
    q = lf.select(
        s.struct.field("count"),
        tagged=s.struct.field("label"),
        renamed=s.struct.rename_fields(["b", "a"]),
        dropped=s.struct.drop(["count", "absent"], strict=False),
        prefixed=s.name.prefix_fields("x_"),
        suffixed=s.name.suffix_fields("_x"),
    )
    assert q.collect_schema() == {
        "count": pl.Int16,
        "tagged": pl.String,
        "renamed": pl.Struct({"b": pl.Int16, "a": pl.String}),
        "dropped": pl.Struct({"label": pl.String}),
        "prefixed": pl.Struct({"x_count": pl.Int16, "x_label": pl.String}),
        "suffixed": pl.Struct({"count_x": pl.Int16, "label_x": pl.String}),
    }
    assert q.collect().rows() == [
        (
            2,
            "yes",
            {"b": 2, "a": "yes"},
            {"label": "yes"},
            {"x_count": 2, "x_label": "yes"},
            {"count_x": 2, "label_x": "yes"},
        ),
        (None, None, None, None, None, None),
    ]
    for key in ("schema_records", "records"):
        count, tagged, renamed, dropped, prefixed, suffixed = shadow_report()[key]
        assert count["operation"] == tagged["operation"] == "struct.field"
        assert count["output"] == "count" and count["aliases"] == []
        assert tagged["output"] == "tagged" and tagged["aliases"] == ["tagged"]
        assert tagged["parameters"] == {"field": "label"}
        assert_typed(count, "Int16")
        assert_typed(tagged, "String")
        assert_typed(renamed, {"Struct": [["b", "Int16"], ["a", "String"]]})
        assert_typed(dropped, {"Struct": [["label", "String"]]})
        assert_typed(
            prefixed, {"Struct": [["x_count", "Int16"], ["x_label", "String"]]}
        )
        assert_typed(
            suffixed, {"Struct": [["count_x", "Int16"], ["label_x", "String"]]}
        )
        assert renamed["parameters"] == {"names": ["b", "a"]}
        assert dropped["parameters"] == {"names": ["count", "absent"], "strict": False}
        assert prefixed["parameters"] == {"prefix": "x_"}
        assert suffixed["parameters"] == {"suffix": "_x"}


@pytest.mark.parametrize("operation", ["field", "drop", "rename"])
def test_struct_invalid_static_fields(shadow_report, operation):
    lf = pl.LazyFrame({"s": [{"n": 2}]})
    s = pl.col("s").struct
    if operation == "field":
        expr, error = s.field("missing"), pl.exceptions.StructFieldNotFoundError
    elif operation == "drop":
        expr, error = s.drop(["missing"]), pl.exceptions.StructFieldNotFoundError
    else:
        expr, error = s.rename_fields(["one", "two"]), pl.exceptions.SchemaError
    with pytest.raises(error):
        lf.select(expr).collect_schema()
    (record,) = shadow_report()["schema_records"]
    assert record["diagnostic_kind"] == "Invalid"
    assert record["oracle"] is None and record["planned"] is None


def test_struct_json_encode_nested_map_and_nonstruct_gap(shadow_report):
    lf = pl.LazyFrame(
        {"s": [{"counts": {"k": 3}}], "n": [2]},
        schema={"s": pl.Struct({"counts": pl.Map(pl.String, pl.Int16)}), "n": pl.Int64},
    )
    q = lf.select(
        structured=pl.col("s").struct.json_encode(),
        scalar=pl.col("n").struct.json_encode(),
    )
    assert q.collect_schema() == {"structured": pl.String, "scalar": pl.String}
    structured, scalar = q.collect().row(0)
    assert json.loads(structured) == {"counts": {"k": 3}}
    assert json.loads(scalar) == 2
    for key in ("schema_records", "records"):
        structured, scalar = shadow_report()[key]
        assert_typed(structured, "String")
        assert scalar["diagnostic_kind"] == "Unsupported"
        assert scalar["oracle"] is None


def test_struct_selector_and_callback_do_not_supply_shadow_fields(shadow_report):
    lf = pl.LazyFrame({"s": [{"x": 1, "y": "two"}]})
    s = pl.col("s")
    expanded = lf.select(s.struct.field("*"))
    renamed = lf.select(out=s.name.map_fields(str.upper))
    assert expanded.collect_schema() == {"x": pl.Int64, "y": pl.String}
    assert expanded.collect().rows() == [(1, "two")]
    assert renamed.collect_schema() == {
        "out": pl.Struct({"X": pl.Int64, "Y": pl.String})
    }
    assert renamed.collect().rows() == [({"X": 1, "Y": "two"},)]
    for key in ("schema_records", "records"):
        selector, callback = shadow_report()[key]
        for record in (selector, callback):
            assert record["diagnostic_kind"] == "Unsupported"
            assert record["oracle"] is None
            assert record["planned"] is None and record["actual"] is None


def test_struct_new_transforms_do_not_widen_historical_field_rule(shadow_report):
    lf = pl.LazyFrame(
        {"s": [{"x": "b"}]}, schema={"s": pl.Struct({"x": pl.Enum(["b", "a"])})}
    )
    s = pl.col("s")
    q = lf.select(renamed=s.name.prefix_fields("p_"), projected=s.struct.field("x"))
    assert q.collect_schema() == {
        "renamed": pl.Struct({"p_x": pl.Enum(["b", "a"])}),
        "projected": pl.Enum(["b", "a"]),
    }
    assert q.collect().rows() == [({"p_x": "b"}, "b")]
    for key in ("schema_records", "records"):
        renamed, projected = shadow_report()[key]
        assert_typed(renamed, {"Struct": [["p_x", {"Enum": ["b", "a"]}]]})
        assert projected["diagnostic_kind"] == "Unsupported"
        assert projected["oracle"] is None
