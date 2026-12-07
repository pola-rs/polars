from datetime import date

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


@pytest.mark.parametrize(
    ("expr", "operation", "metadata", "value"),
    [
        (pl.col("b").bin.contains(b"\xa9"), "contains", "Boolean", True),
        (pl.col("b").bin.starts_with(b"\xff"), "starts_with", "Boolean", False),
        (pl.col("b").bin.ends_with(b"x"), "ends_with", "Boolean", True),
        (pl.col("b").bin.find("x"), "find", "UInt32", 2),
        (pl.col("b").bin.find(pl.lit(None)), "find", "UInt32", None),
        (pl.col("b").bin.size(), "size_bytes", "UInt32", 3),
        (pl.col("b").bin.slice(-2), "slice", "Binary", b"\xa9x"),
        (pl.col("b").bin.head(-1), "head", "Binary", b"\xc3\xa9"),
        (pl.col("b").bin.tail(1), "tail", "Binary", b"x"),
        (pl.col("b").bin.get(-2), "get", "UInt8", 169),
        (pl.col("b").bin.get(4, null_on_oob=True), "get", "UInt8", None),
    ],
)
def test_byte_matching_and_indexing(shadow_report, expr, operation, metadata, value):
    q = pl.LazyFrame({"b": [b"\xc3\xa9x"]}).select(out=expr)
    assert q.collect()["out"].to_list() == [value]
    (record,) = shadow_report()["records"]
    assert record["operation"] == f"bin.{operation}"
    assert record["family"] == "bytes"
    assert record["oracle"] == record["planned"] == record["actual"] == metadata
    assert record["plan_matches"] is record["actual_matches"] is True


@pytest.mark.parametrize(
    ("patterns", "inner_metadata"),
    [([b"x"], "Binary"), (["x"], "String")],
)
def test_find_many_binary_or_string_list(shadow_report, patterns, inner_metadata):
    q = pl.LazyFrame({"b": [b"\xc3\xa9Xx"], "patterns": [patterns]}).select(
        out=pl.col("b").bin.find_many("patterns", ascii_case_insensitive=True)
    )
    assert q.collect()["out"].to_list() == [[2, 3]]
    (record,) = shadow_report()["records"]
    assert record["operation"] == "bin.find_many"
    assert record["inputs"][1] == {
        "column": "patterns",
        "dtype": {"List": inner_metadata},
    }
    assert record["parameters"] == {
        "ascii_case_insensitive": True,
        "overlapping": False,
        "leftmost": False,
    }
    assert record["oracle"] == record["planned"] == record["actual"] == "List(UInt32)"


@pytest.mark.parametrize(
    ("data", "expr", "operation", "metadata", "value"),
    [
        (b"\x00\xff", pl.col("b").bin.encode("hex"), "hex_encode", "String", "00ff"),
        (b"00ff", pl.col("b").bin.decode("hex"), "hex_decode", "Binary", b"\x00\xff"),
        (b"ab", pl.col("b").bin.encode("base64"), "base64_encode", "String", "YWI="),
        (
            b"YWI=",
            pl.col("b").bin.decode("base64"),
            "base64_decode",
            "Binary",
            b"ab",
        ),
        (
            b"?",
            pl.col("b").bin.decode("base64", strict=False),
            "base64_decode",
            "Binary",
            None,
        ),
    ],
)
def test_binary_encoding(shadow_report, data, expr, operation, metadata, value):
    q = pl.LazyFrame({"b": [data]}).select(out=expr)
    assert q.collect()["out"].to_list() == [value]
    (record,) = shadow_report()["records"]
    assert record["operation"] == f"bin.{operation}"
    assert record["oracle"] == record["planned"] == record["actual"] == metadata
    if operation.endswith("_decode"):
        assert record["parameters"]["strict"] is (data != b"?")


@pytest.mark.parametrize(
    ("data", "dtype", "metadata", "endianness", "value"),
    [
        (b"\x01\x02", pl.UInt16, "UInt16", "little", 513),
        (b"\x01\x02", pl.UInt16, "UInt16", "big", 258),
        (b"\x01\x00\x00\x00", pl.Date, "Date", "little", date(1970, 1, 2)),
        (
            b"\x01\x00\x02\x00",
            pl.Array(pl.UInt16, 2),
            {"Array": ["UInt16", 2]},
            "little",
            [1, 2],
        ),
        (b"", pl.Array(pl.UInt8, 0), {"Array": ["UInt8", 0]}, "little", []),
        (b"\x01", pl.UInt16, "UInt16", "little", None),
    ],
)
def test_literal_reinterpret_target(
    shadow_report, data, dtype, metadata, endianness, value
):
    q = pl.LazyFrame({"b": [data]}).select(
        out=pl.col("b").bin.reinterpret(dtype=dtype, endianness=endianness)
    )
    result = q.collect()
    assert result.schema == {"out": dtype}
    assert result["out"].to_list() == [value]
    (record,) = shadow_report()["records"]
    assert record["operation"] == "bin.reinterpret"
    assert record["parameters"] == {
        "target": metadata,
        "little_endian": endianness == "little",
    }
    assert record["oracle"] == record["planned"] == record["actual"] == metadata


@pytest.mark.parametrize(
    ("expr", "operation", "engine_diagnostic", "diagnostic_path"),
    [
        (
            pl.col("b").bin.reinterpret(dtype=pl.String),
            "reinterpret",
            "cannot reinterpret binary to dtype",
            "target:",
        ),
        (
            pl.col("b").bin.reinterpret(dtype=pl.Array(pl.UInt16, (2, 2))),
            "reinterpret",
            "reinterpret to a linear Array",
            "target.element:",
        ),
        (
            pl.col("b").bin.find_many("patterns"),
            "find_many",
            "flat.*datatype is invalid",
            "operand[1]:",
        ),
    ],
)
def test_binary_invalid_domains(
    shadow_report, expr, operation, engine_diagnostic, diagnostic_path
):
    q = pl.LazyFrame({"b": [b"\x01\x00"], "patterns": [b"\x01"]}).select(out=expr)
    with pytest.raises(pl.exceptions.InvalidOperationError, match=engine_diagnostic):
        q.collect_schema()
    (r,) = shadow_report()["schema_records"]
    assert r["operation"] == f"bin.{operation}"
    assert r["diagnostic_kind"] == "Invalid"
    assert r["diagnostic"].startswith(diagnostic_path)
    assert r["oracle"] is r["planned"] is r["actual"] is None


def test_binary_dynamic_target_is_not_guessed(shadow_report):
    result = (
        pl.LazyFrame(
            {"b": [b"\x01\x00"], "target": [0]}, schema_overrides={"target": pl.UInt16}
        )
        .select(out=pl.col("b").bin.reinterpret(dtype=pl.dtype_of("target")))
        .collect()
    )
    assert result["out"].to_list() == [1]
    (r,) = shadow_report()["records"]
    assert r["operation"] == "bin.reinterpret"
    assert r["diagnostic_kind"] == "Unsupported"
    assert r["oracle"] is None
    assert r["planned"] == r["actual"] == "UInt16"
