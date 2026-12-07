import io
from datetime import date
from decimal import Decimal

import polars as pl
import polars.selectors as cs
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414
from polars.functions.lazy import _row_encode


def test_hash_has_uint64_width_and_equal_rows_hash_equally(shadow_report):
    q = pl.LazyFrame({"s": [[1, 2], [1, 2]]}).select(out=pl.col("s").hash(seed=9))
    result = q.collect()["out"]
    assert result.len() == 2
    assert result[0] == result[1]
    assert result.null_count() == 0
    (r,) = shadow_report()["records"]
    assert r["operation"] == "hash"
    assert r["family"] == "representation"
    assert r["parameters"] == {"seed": 9}
    assert r["oracle"] == r["planned"] == r["actual"] == "UInt64"


def test_mm3_hash_matches_iceberg_reference(shadow_report):
    q = pl.LazyFrame({"s": ["iceberg", None]}).select(out=pl.col("s")._mm3_hash())
    assert q.collect()["out"].to_list() == [1210000089, None]
    (r,) = shadow_report()["records"]
    assert r["operation"] == "mm3_hash"
    assert r["oracle"] == r["planned"] == r["actual"] == "Int32"


def test_physical_repr_keeps_nested_structure(shadow_report):
    q = pl.LazyFrame(
        {"a": [{"days": [date(1970, 1, 2)], "amount": Decimal("1.25")}]},
        schema={"a": pl.Struct({"days": pl.List(pl.Date), "amount": pl.Decimal(4, 2)})},
    ).select(out=pl.col("a").to_physical())
    assert q.collect()["out"].to_list() == [{"days": [1], "amount": 125}]
    (r,) = shadow_report()["records"]
    assert r["operation"] == "to_physical"
    assert r["inputs"][0]["dtype"] == {
        "Struct": [["days", {"List": "Date"}], ["amount", {"Decimal": [4, 2]}]],
    }
    assert r["oracle"] == r["planned"] == r["actual"]
    assert r["actual"] == {"Struct": [["days", "List(Int32)"], ["amount", "Int128"]]}


def test_row_layout_and_decode_restore_logical_types(shadow_report):
    lf = pl.LazyFrame(
        {"d": [date(1970, 1, 2)], "a": [Decimal("1.25")]},
        schema={"d": pl.Date, "a": pl.Decimal(4, 2)},
    )
    row = _row_encode(
        ["d", "a"], descending=[True], nulls_last=[True, False], output="binary"
    )
    q = lf.select(
        packed=row,
        restored=row._row_decode(
            ["d", "a"],
            [pl.Date, pl.Decimal(4, 2)],
            descending=[True, True],
            nulls_last=[True, False],
            output="binary",
        ),
    )
    result = q.collect()
    assert result["packed"].dtype == pl.Binary
    assert result["restored"].to_list() == [
        {"d": date(1970, 1, 2), "a": Decimal("1.25")}
    ]
    records = {r["output"]: r for r in shadow_report()["records"]}
    assert records.keys() == {"packed", "restored"}
    encoded = records["packed"]
    decoded = records["restored"]
    assert encoded["operation"] == "row_encode"
    assert encoded["parameters"]["variant"]["descending"] == [True]
    assert encoded["oracle"] == encoded["planned"] == encoded["actual"] == "Binary"
    assert decoded["operation"] == "row_decode"
    expected = {"Struct": [["d", "Date"], ["a", {"Decimal": [4, 2]}]]}
    assert decoded["oracle"] == decoded["planned"] == decoded["actual"] == expected


def test_optimal_row_layout_can_pass_through_utf8_as_binary(shadow_report):
    q = pl.LazyFrame({"s": ["oak"]}).select(out=_row_encode(["s"], output="optimal"))
    assert q.collect()["out"].to_list() == [b"oak"]
    (r,) = shadow_report()["records"]
    assert r["operation"] == "row_encode"
    assert r["parameters"]["output"] == "optimal"
    assert r["oracle"] == r["planned"] == r["actual"] == "Binary"


@pytest.mark.parametrize(
    ("expr", "source", "data", "metadata", "value"),
    [
        (pl.col("x").reinterpret(signed=True), pl.UInt32, 2**32 - 1, "Int32", -1),
        (pl.col("x").reinterpret(signed=False), pl.Int32, -1, "UInt32", 2**32 - 1),
        (
            pl.col("x").reinterpret(dtype=pl.Float32),
            pl.UInt32,
            0x3F800000,
            "Float32",
            1.0,
        ),
        (
            pl.col("x").reinterpret(dtype=pl.Decimal(4, 2)),
            pl.Int128,
            125,
            {"Decimal": [4, 2]},
            Decimal("1.25"),
        ),
    ],
)
def test_numeric_bit_reinterpret(shadow_report, expr, source, data, metadata, value):
    q = pl.LazyFrame({"x": [data]}, schema={"x": source}).select(out=expr)
    assert q.collect()["out"].item() == value
    (r,) = shadow_report()["records"]
    assert r["operation"] == "reinterpret"
    assert r["oracle"] == r["planned"] == r["actual"] == metadata


def test_reinterpret_rejects_different_width_at_schema_boundary(shadow_report):
    q = pl.LazyFrame({"x": [1]}, schema={"x": pl.Int32}).select(
        out=pl.col("x").reinterpret(dtype=pl.Float64)
    )
    with pytest.raises(pl.exceptions.InvalidOperationError, match="cannot reinterpret"):
        q.collect_schema()
    (r,) = shadow_report()["schema_records"]
    assert r["operation"] == "reinterpret"
    assert r["diagnostic_kind"] == "Invalid"
    assert r["oracle"] is r["planned"] is r["actual"] is None


def test_replacement_source_and_explicit_target(shadow_report):
    lf = pl.LazyFrame({"x": ["a", "c"]})
    result = lf.select(
        preserved=pl.col("x").replace("a", "z"),
        changed=pl.col("x").replace_strict(
            ["a", "b"],
            pl.Series([2, 4], dtype=pl.UInt8),
            default=pl.lit(0, pl.UInt8),
            return_dtype=pl.UInt8,
        ),
    ).collect()
    assert result.to_dict(as_series=False) == {
        "preserved": ["z", "c"],
        "changed": [2, 0],
    }
    records = {r["output"]: r for r in shadow_report()["records"]}
    assert records.keys() == {"preserved", "changed"}
    preserved, changed = records["preserved"], records["changed"]
    assert preserved["operation"] == "replace"
    assert (
        preserved["oracle"] == preserved["planned"] == preserved["actual"] == "String"
    )
    assert changed["operation"] == "replace_strict"
    assert changed["parameters"] == {"target": "UInt8"}
    assert changed["oracle"] == changed["planned"] == changed["actual"] == "UInt8"


def test_strict_replacement_scalar_proves_nonempty_mapping(shadow_report):
    q = pl.LazyFrame({"x": [1, 1]}).select(out=pl.col("x").replace_strict(1, "yes"))
    assert q.collect()["out"].to_list() == ["yes", "yes"]
    (r,) = shadow_report()["records"]
    assert r["inputs"][1] == {"int": "1"}
    assert r["oracle"] == r["planned"] == r["actual"] == "String"


def test_strict_replacement_without_mapping_provenance_is_unsupported(shadow_report):
    q = pl.LazyFrame({"x": ["a"]}).select(out=pl.col("x").replace_strict(["a"], [1]))
    assert q.collect()["out"].to_list() == [1]
    (r,) = shadow_report()["records"]
    assert r["operation"] == "replace_strict"
    assert r["diagnostic_kind"] == "Unsupported"
    assert r["oracle"] is None
    assert r["planned"] == r["actual"] == "Int64"


@pytest.mark.parametrize("message", [None, "bad value"])
def test_raise_error_has_null_type_and_value_error(shadow_report, message):
    # RaiseError is an original DSL node without a public Python constructor.
    expr = pl.Expr.deserialize(
        io.StringIO('{"Function":{"input":[{"Column":"s"}],"function":"RaiseError"}}'),
        format="json",
    )
    q = pl.LazyFrame({"s": [message]}, schema={"s": pl.String}).select(out=expr)
    if message is None:
        assert q.collect()["out"].to_list() == [None]
    else:
        with pytest.raises(pl.exceptions.ComputeError, match=message):
            q.collect()
    (r,) = shadow_report()["records"]
    assert r["operation"] == "raise_error"
    assert r["oracle"] == r["planned"] == "Null"
    assert r["actual"] == ("Null" if message is None else None)


@pytest.mark.parametrize(
    ("expr", "operation", "metadata", "values"),
    [
        (pl.Int32.to_dtype_expr().display(), "dtype.display", "String", ["i32"]),
        (pl.Int32.to_dtype_expr() == pl.Int64, "dtype.eq", "Boolean", [False]),
        (
            pl.Int32.to_dtype_expr().matches(cs.integer()),
            "dtype.matches",
            "Boolean",
            [True],
        ),
        (
            pl.Decimal(4, 2).to_dtype_expr().default_value(),
            "dtype.default_value",
            {"Decimal": [4, 2]},
            [Decimal("0.00")],
        ),
        (
            pl.Array(pl.String, 2).to_dtype_expr().arr.width(),
            "dtype.arr.width",
            "UInt32",
            [2],
        ),
        (
            pl.Array(pl.String, (2, 3)).to_dtype_expr().arr.shape(),
            "dtype.arr.shape",
            "UInt32",
            [2, 3],
        ),
        (
            pl.Struct({"d": pl.Date, "a": pl.Int64})
            .to_dtype_expr()
            .struct.field_names(),
            "dtype.struct.field_names",
            "String",
            ["d", "a"],
        ),
    ],
)
def test_literal_dtype_functions(shadow_report, expr, operation, metadata, values):
    q = pl.LazyFrame({"x": [0]}).select(out=expr)
    assert q.collect()["out"].to_list() == values
    (r,) = shadow_report()["records"]
    assert r["operation"] == operation
    assert r["inputs"] == []
    assert r["oracle"] == r["planned"] == r["actual"] == metadata


def test_schema_dependent_dtype_expression_is_not_guessed(shadow_report):
    q = pl.LazyFrame({"x": [7]}, schema={"x": pl.Int16}).select(
        out=pl.dtype_of("x").display()
    )
    assert q.collect()["out"].to_list() == ["i16"]
    (r,) = shadow_report()["records"]
    assert r["operation"] == "dtype.display"
    assert r["diagnostic_kind"] == "Unsupported"
    assert r["oracle"] is None
    assert r["planned"] == r["actual"] == "String"
