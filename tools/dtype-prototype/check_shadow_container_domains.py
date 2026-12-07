from datetime import datetime
from decimal import Decimal
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def test_list_get_and_array_keep_nested_metadata(shadow_report):
    domain = pl.Enum(["idle", "busy"])
    tz = ZoneInfo("Europe/Amsterdam")
    row = {"state": "busy", "stamp": datetime(2026, 1, 1, tzinfo=tz)}
    inner = pl.Struct({"state": domain, "stamp": pl.Datetime("us", str(tz))})
    q = pl.LazyFrame({"xs": [[row]]}, schema={"xs": pl.List(inner)}).select(
        element=pl.col("xs").list.get(-1, null_on_oob=True),
        array=pl.col("xs").list.to_array(1),
    )
    expected = {"element": inner, "array": pl.Array(inner, 1)}
    assert q.collect_schema() == expected
    result = q.collect()
    assert result.schema == expected
    assert result.to_dict(as_series=False) == {"element": [row], "array": [[row]]}
    get, array = shadow_report()["records"]
    metadata = {
        "Struct": [
            ["state", {"Enum": ["idle", "busy"]}],
            ["stamp", {"Datetime": ["us", str(tz)]}],
        ]
    }
    assert get["operation"] == "list.get"
    assert get["inputs"][1] == {"int": "-1"}
    assert get["oracle"] == metadata
    assert array["operation"] == "list.to_array"
    assert array["oracle"] == {"Array": [metadata, 1]}
    assert get["actual_matches"] is True and array["actual_matches"] is True


def test_list_membership_distinguishes_inexact_casts_from_nulls(shadow_report):
    domain = pl.Enum(["on", "off"])
    q = pl.LazyFrame(
        {
            "tiny": [[None, 255], [None, 0]],
            "wide": [256, 0],
            "labels": [["on"], ["off"]],
            "word": ["missing", "off"],
            "tag": ["on", "off"],
            "strings": [["bad", "on"], ["bad"]],
        },
        schema_overrides={
            "tiny": pl.List(pl.UInt8),
            "labels": pl.List(domain),
            "tag": domain,
        },
    ).select(
        guarded=pl.col("tiny").list.contains(pl.col("wide"), nulls_equal=True),
        exact_literal=pl.col("tiny").list.contains(-1, nulls_equal=True),
        missing=pl.col("tiny").list.contains(None, nulls_equal=True),
        enum_haystack=pl.col("labels").list.contains(pl.col("word")),
        enum_needle=pl.col("strings").list.contains(pl.col("tag")),
    )
    result = q.collect()
    assert result.to_dict(as_series=False) == {
        "guarded": [False, True],
        "exact_literal": [False, False],
        "missing": [True, True],
        "enum_haystack": [False, True],
        "enum_needle": [True, False],
    }
    records = shadow_report()["records"]
    assert len(records) == 5
    assert records[1]["inputs"][1] == {"int": "-1"}
    assert records[2]["inputs"][1] == {"typed": "Null"}
    assert all(
        r["operation"] == "list.contains"
        and r["oracle"] == "Boolean"
        and r["actual_matches"] is True
        for r in records
    )


def test_numeric_membership_keeps_the_integer_float_boundary(shadow_report):
    q = pl.LazyFrame({"xs": [[1]], "f": [1.0]}).select(
        out=pl.col("xs").list.contains(pl.col("f"))
    )
    with pytest.raises(pl.exceptions.InvalidOperationError):
        q.collect()
    (r,) = shadow_report()["records"]
    assert r["operation"] == "list.contains"
    assert r["diagnostic_kind"] == "Invalid"
    assert r["oracle"] is None and r["actual"] is None


def test_list_membership_for_identically_typed_struct_keys(shadow_report):
    key = pl.Struct({"name": pl.Enum(["east", "west"]), "id": pl.Int16})
    east = {"name": "east", "id": 1}
    west = {"name": "west", "id": 1}
    q = pl.LazyFrame(
        {"keys": [[east, west], [west]], "needle": [east, east]},
        schema={"keys": pl.List(key), "needle": key},
    ).select(out=pl.col("keys").list.contains(pl.col("needle")))
    result = q.collect()
    assert result.schema == {"out": pl.Boolean}
    assert result["out"].to_list() == [True, False]
    (r,) = shadow_report()["records"]
    assert r["oracle"] == "Boolean" and r["actual_matches"] is True


def test_concat_list_variadic_typed_and_null_elements(shadow_report):
    q = pl.LazyFrame(
        {"xs": [[1, 2]], "mid": [3], "missing": [[None]]},
        schema={"xs": pl.List(pl.UInt8), "mid": pl.Int16, "missing": pl.List(pl.Null)},
    ).select(out=pl.concat_list("xs", "mid", "missing", pl.lit(4, pl.Int8)))
    result = q.collect()
    assert result.schema == {"out": pl.List(pl.Int16)}
    assert result["out"].to_list() == [[1, 2, 3, None, 4]]
    (r,) = shadow_report()["records"]
    assert r["operation"] == "concat_list" and len(r["inputs"]) == 4
    assert r["oracle"] == "List(Int16)" and r["actual_matches"] is True


def test_concat_list_recurses_through_matching_fields(shadow_report):
    domain = pl.Enum(["small", "large"])
    a = {"c": "small", "d": Decimal("12.0")}
    b = {"c": "large", "d": Decimal("1.234")}
    q = pl.LazyFrame(
        {"a": [[a]], "b": [b]},
        schema={
            "a": pl.List(pl.Struct({"c": domain, "d": pl.Decimal(4, 1)})),
            "b": pl.Struct({"c": domain, "d": pl.Decimal(4, 3)}),
        },
    ).select(out=pl.concat_list("a", "b"))
    result = q.collect()
    out = pl.List(pl.Struct({"c": domain, "d": pl.Decimal(6, 3)}))
    assert result.schema == {"out": out}
    assert result["out"].to_list() == [[{"c": "small", "d": Decimal("12.000")}, b]]
    (r,) = shadow_report()["records"]
    assert r["oracle"] == {
        "List": {
            "Struct": [["c", {"Enum": ["small", "large"]}], ["d", {"Decimal": [6, 3]}]]
        }
    }
    assert r["actual_matches"] is True


def test_concat_arr_adds_widths_and_preserves_a_typed_null(shadow_report):
    q = pl.LazyFrame(
        {"wide": [[1, 2]], "narrow": [[3]], "flat": [4]},
        schema={
            "wide": pl.Array(pl.Int16, 2),
            "narrow": pl.Array(pl.Int16, 1),
            "flat": pl.Int16,
        },
    ).select(out=pl.concat_arr("wide", "narrow", "flat", pl.lit(None, pl.Int16)))
    result = q.collect()
    assert result.schema == {"out": pl.Array(pl.Int16, 5)}
    assert result["out"].to_list() == [[1, 2, 3, 4, None]]
    (r,) = shadow_report()["records"]
    assert r["operation"] == "arr.concat"
    assert r["oracle"] == {"Array": ["Int16", 5]}
    assert r["actual_matches"] is True


def test_array_dot_widens_before_multiplication(shadow_report):
    value = 2**63 + 1
    frame = pl.LazyFrame(
        {
            "unsigned": [[value]],
            "signed": [[-1]],
            "integer": [[2, 3]],
            "single": [[1.0, 3.0]],
            "unsigned_flat": [value],
            "signed_flat": [-1],
        },
        schema={
            "unsigned": pl.Array(pl.UInt64, 1),
            "signed": pl.Array(pl.Int64, 1),
            "integer": pl.Array(pl.Int32, 2),
            "single": pl.Array(pl.Float32, 2),
            "unsigned_flat": pl.UInt64,
            "signed_flat": pl.Int64,
        },
    )
    result = frame.select(
        dot=pl.col("unsigned").arr.dot("signed"),
        mixed=pl.col("integer").arr.dot("single"),
        collected=pl.concat_list("unsigned_flat", "signed_flat"),
    ).collect()
    assert result.schema == {
        "dot": pl.Int128,
        "mixed": pl.Float64,
        "collected": pl.List(pl.Int128),
    }
    assert result.to_dict(as_series=False) == {
        "dot": [-value],
        "mixed": [11.0],
        "collected": [[value, -1]],
    }
    records = {r["output"]: r for r in shadow_report()["records"]}
    assert records["dot"]["oracle"] == "Int128"
    assert records["mixed"]["oracle"] == "Float64"
    assert records["collected"]["oracle"] == "List(Int128)"
    assert records["dot"]["actual_matches"] is True
    assert records["mixed"]["actual_matches"] is True
    assert records["collected"]["actual_matches"] is True


def test_array_dot_missing_kernel_is_not_an_invalid_width(shadow_report):
    q = pl.LazyFrame(
        {"a": [[1.0]], "b": [[2.0]]},
        schema={"a": pl.Array(pl.Float16, 1), "b": pl.Array(pl.Float16, 1)},
    ).select(out=pl.col("a").arr.dot("b"))
    with pytest.raises(pl.exceptions.InvalidOperationError, match="arr.dot"):
        q.collect_schema()
    (r,) = shadow_report()["schema_records"]
    assert r["diagnostic_kind"] == "Unsupported"
    assert r["oracle"] is None


def test_array_dot_rejects_mismatched_widths(shadow_report):
    q = pl.LazyFrame(
        {"a": [[1]], "b": [[2, 3]]},
        schema={"a": pl.Array(pl.Int32, 1), "b": pl.Array(pl.Int32, 2)},
    ).select(out=pl.col("a").arr.dot("b"))
    with pytest.raises(pl.exceptions.ShapeError, match="equal array widths"):
        q.collect_schema()
    (r,) = shadow_report()["schema_records"]
    assert r["diagnostic_kind"] == "Invalid"
    assert r["oracle"] is None
