from datetime import UTC, date, datetime
from decimal import Decimal

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


@pytest.mark.parametrize(
    ("expr", "operation", "dtype", "metadata", "value"),
    [
        (pl.col("s").str.len_bytes(), "len_bytes", pl.UInt32, "UInt32", 4),
        (pl.col("s").str.len_chars(), "len_chars", pl.UInt32, "UInt32", 3),
        (pl.col("s").str.to_uppercase(), "to_uppercase", pl.String, "String", "É-3"),
        (pl.col("s").str.contains(r"\d"), "contains", pl.Boolean, "Boolean", True),
        (pl.col("s").str.starts_with("é"), "starts_with", pl.Boolean, "Boolean", True),
        (pl.col("s").str.find("-"), "find", pl.UInt32, "UInt32", 1),
        (pl.col("s").str.extract(r"(\d+)"), "extract", pl.String, "String", "3"),
        (
            pl.col("s").str.extract_all(r"\d"),
            "extract_all",
            pl.List(pl.String),
            {"List": "String"},
            ["3"],
        ),
        (
            pl.col("s").str.replace_all("-", ":"),
            "replace_all",
            pl.String,
            "String",
            "é:3",
        ),
        (pl.col("s").str.strip_chars(), "strip_chars", pl.String, "String", "é-3"),
        (pl.col("s").str.slice(-2, None), "slice", pl.String, "String", "-3"),
        (pl.col("s").str.pad_end(5, "."), "pad_end", pl.String, "String", "é-3.."),
        (pl.col("s").str.to_code_point(), "to_code_point", pl.UInt32, "UInt32", 233),
        (pl.col("s").str.encode("hex"), "hex_encode", pl.String, "String", "c3a92d33"),
    ],
)
def test_string_fixed_results(shadow_report, expr, operation, dtype, metadata, value):
    q = pl.LazyFrame({"s": ["é-3"]}).select(out=expr)
    assert q.collect_schema() == {"out": dtype}
    out = q.collect()
    assert out.schema == {"out": dtype}
    assert out["out"].to_list() == [value]
    (record,) = shadow_report()["records"]
    assert record["operation"] == f"str.{operation}"
    assert record["family"] == "string"
    assert record["oracle"] == record["planned"] == record["actual"] == metadata


def test_integer_code_points_and_formatting(shadow_report):
    out = (
        pl.LazyFrame({"number": [233]}, schema={"number": pl.UInt16})
        .select(
            code=pl.col("number").str.from_code_point(),
            formatted=pl.format("{:04X}", "number"),
            joined=pl.concat_str("number", pl.lit("!")),
        )
        .collect()
    )
    assert out.to_dict(as_series=False) == {
        "code": ["é"],
        "formatted": ["00E9"],
        "joined": ["233!"],
    }
    records = {r["output"]: r for r in shadow_report()["records"]}
    assert {output: r["operation"] for output, r in records.items()} == {
        "code": "str.from_code_point",
        "formatted": "str.format",
        "joined": "str.concat_horizontal",
    }
    assert records["formatted"]["parameters"]["specs"] == ["04X"]
    for r in records.values():
        assert r["oracle"] == r["planned"] == r["actual"] == "String"


def test_fixed_split_and_capture_fields(shadow_report):
    s = pl.col("s").str
    out = (
        pl.LazyFrame({"s": ["abc-42-9"]})
        .select(
            exact=s.split_exact("-", 2),
            remainder=s.splitn("-", 2),
            captures=s.extract_groups(r"(?P<word>[a-z]+)-(\d+)"),
        )
        .collect()
    )
    assert out.to_dict(as_series=False) == {
        "exact": [{"field_0": "abc", "field_1": "42", "field_2": "9"}],
        "remainder": [{"field_0": "abc", "field_1": "42-9"}],
        "captures": [{"word": "abc", "2": "42"}],
    }
    expected = {
        "exact": {
            "Struct": [
                ["field_0", "String"],
                ["field_1", "String"],
                ["field_2", "String"],
            ]
        },
        "remainder": {"Struct": [["field_0", "String"], ["field_1", "String"]]},
        "captures": {"Struct": [["word", "String"], ["2", "String"]]},
    }
    records = {r["output"]: r for r in shadow_report()["records"]}
    assert records.keys() == expected.keys()
    assert (
        records["exact"]["parameters"]["n"]
        == records["remainder"]["parameters"]["n"]
        == 2
    )
    for output, r in records.items():
        assert r["oracle"] == r["planned"] == r["actual"] == expected[output]


def test_format_without_operands_is_named_literal(shadow_report):
    q = pl.LazyFrame({}).select(pl.format("{{ok}}"))
    assert q.collect().to_dict(as_series=False) == {"literal": ["{ok}"]}
    (r,) = shadow_report()["records"]
    assert r["inputs"] == [] and r["output"] == "literal"
    assert r["oracle"] == "String" and r["actual_matches"] and r["plan_matches"]


def test_string_multi_pattern_list_domain(shadow_report):
    s = pl.col("s").str
    patterns = pl.col("patterns").first()
    out = (
        pl.LazyFrame({"s": ["é a"], "patterns": [["a"]], "replacements": [["b"]]})
        .select(
            contains_any=s.contains_any(patterns),
            extract_many=s.extract_many(patterns),
            find_many=s.find_many(patterns),
            replace_many=s.replace_many(patterns, pl.col("replacements").first()),
        )
        .collect()
    )
    assert out.to_dict(as_series=False) == {
        "contains_any": [True],
        "extract_many": [["a"]],
        "find_many": [[2]],
        "replace_many": ["é b"],
    }
    expected = {
        "contains_any": "Boolean",
        "extract_many": {"List": "String"},
        "find_many": "List(UInt32)",
        "replace_many": "String",
    }
    records = {r["output"]: r for r in shadow_report()["records"]}
    assert records.keys() == expected.keys()
    for output, r in records.items():
        assert r["operation"] == f"str.{output}"
        patterns = r["inputs"][1]
        assert patterns["operation"] == "agg.first" and patterns["oracle"] == {
            "List": "String"
        }
        assert patterns["inputs"] == [
            {"column": "patterns", "dtype": {"List": "String"}}
        ]
        assert r["oracle"] == r["planned"] == r["actual"] == expected[output]


@pytest.mark.parametrize(
    ("text", "expr", "operation", "metadata", "value"),
    [
        (
            "ff",
            pl.col("s").str.to_integer(base=16, dtype=pl.UInt8),
            "to_integer",
            "UInt8",
            255,
        ),
        (
            "1.25",
            pl.col("s").str.to_decimal(scale=2),
            "to_decimal",
            {"Decimal": [38, 2]},
            Decimal("1.25"),
        ),
        ("c3a9", pl.col("s").str.decode("hex"), "hex_decode", "Binary", b"\xc3\xa9"),
        (
            '{"a":[2]}',
            pl.col("s").str.json_decode(pl.Struct({"a": pl.List(pl.Int16)})),
            "json_decode",
            {"Struct": [["a", "List(Int16)"]]},
            {"a": [2]},
        ),
        (
            "2025-01-02",
            pl.col("s").str.to_date("%F"),
            "strptime",
            "Date",
            date(2025, 1, 2),
        ),
        (
            "2025-01-02 01:30+0100",
            pl.col("s").str.to_datetime("%F %H:%M%z", time_unit="ms"),
            "strptime",
            {"Datetime": ["ms", "UTC"]},
            datetime(2025, 1, 2, 0, 30, tzinfo=UTC),
        ),
    ],
)
def test_string_parsing_targets(shadow_report, text, expr, operation, metadata, value):
    result = pl.LazyFrame({"s": [text]}).select(out=expr).collect()
    assert result["out"].to_list() == [value]
    (r,) = shadow_report()["records"]
    assert r["operation"] == f"str.{operation}"
    assert r["oracle"] == r["planned"] == r["actual"] == metadata
    if operation in {"to_integer", "json_decode"}:
        assert r["parameters"]["target"] == metadata


def test_json_dtype_expression_is_not_guessed(shadow_report):
    q = pl.LazyFrame(
        {"s": ["[1,2]"], "example": [[0]]},
        schema={"s": pl.String, "example": pl.List(pl.Int16)},
    ).select(out=pl.col("s").str.json_decode(pl.dtype_of("example")))
    result = q.collect()
    assert result.schema == {"out": pl.List(pl.Int16)}
    assert result["out"].to_list() == [[1, 2]]
    (r,) = shadow_report()["records"]
    assert r["operation"] == "str.json_decode"
    assert r["parameters"]["target"] == {"unavailable": "nonliteral dtype expression"}
    assert r["diagnostic_kind"] == "Unsupported"
    assert r["oracle"] is None
    assert r["planned"] == r["actual"] == "List(Int16)"
