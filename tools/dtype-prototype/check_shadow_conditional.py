from decimal import Decimal

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def assert_typed(record, dtype):
    assert record["diagnostic_kind"] is None
    assert record["oracle"] == record["planned"] == dtype
    assert record["plan_matches"] is True
    if record["phase"] == "returned":
        assert record["actual"] == dtype
        assert record["actual_matches"] is True


def test_ternary_output_name_and_branch_order(shadow_report):
    frame = pl.LazyFrame(
        {"predicate": [True, False, None], "small": [1, 2, 3], "wide": [4, 5, 6]},
        schema={"predicate": pl.Boolean, "small": pl.Int8, "wide": pl.Int16},
    )
    q = frame.select(pl.when("predicate").then("small").otherwise("wide"))
    assert q.collect_schema() == {"small": pl.Int16}
    assert q.collect()["small"].to_list() == [1, 5, 6]
    for key in ("schema_records", "records"):
        (record,) = shadow_report()[key]
        assert record["operation"] == "ternary" and record["output"] == "small"
        assert [x["column"] for x in record["inputs"]] == ["predicate", "small", "wide"]
        assert_typed(record, "Int16")


def test_null_branch_preserves_nested_domain(shadow_report):
    dtype = pl.List(pl.Enum(["b", "a"]))
    frame = pl.LazyFrame(
        {"take": [True, False], "items": [["a"], ["b"]]},
        schema={"take": pl.Boolean, "items": dtype},
    )
    q = frame.select(out=pl.when("take").then("items"))
    assert q.collect_schema() == {"out": dtype}
    assert q.collect()["out"].to_list() == [["a"], None]
    for key in ("schema_records", "records"):
        (record,) = shadow_report()[key]
        assert record["inputs"][2] == {"typed": "Null"}
        assert_typed(record, {"List": {"Enum": ["b", "a"]}})


def test_coalesce_nary_preserves_float_widening_and_null_identity(shadow_report):
    frame = pl.LazyFrame(
        {
            "missing": [None, None, None],
            "early": [1.5, None, None],
            "late": [9.5, 2.5, None],
        },
        schema={"missing": pl.Null, "early": pl.Float32, "late": pl.Float64},
    )
    q = frame.select(pl.coalesce("missing", "early", "late"))
    assert q.collect_schema() == {"missing": pl.Float64}
    assert q.collect()["missing"].to_list() == [1.5, 2.5, None]
    for key in ("schema_records", "records"):
        (record,) = shadow_report()[key]
        assert record["operation"] == "coalesce"
        assert len(record["inputs"]) == 3
        assert_typed(record, "Float64")


def test_binary_decimal_coalesce_keeps_integral_digits_and_scale(shadow_report):
    frame = pl.LazyFrame(
        {"a": [Decimal("12.34"), None], "b": [None, Decimal("0.567")]},
        schema={"a": pl.Decimal(4, 2), "b": pl.Decimal(4, 3)},
    )
    q = frame.select(pl.coalesce("a", "b"))
    assert q.collect_schema() == {"a": pl.Decimal(5, 3)}
    assert q.collect()["a"].to_list() == [Decimal("12.340"), Decimal("0.567")]
    for key in ("schema_records", "records"):
        (record,) = shadow_report()[key]
        assert record["family"] == "arithmetic"
        assert_typed(record, {"Decimal": [5, 3]})


def test_fill_uses_concrete_receiver_or_replaces_null_dtype(shadow_report):
    frame = pl.LazyFrame(
        {
            "receiver": [1, None],
            "narrow": [2, 3],
            "nulls": [None, None],
            "text": ["a", "b"],
        },
        schema={
            "receiver": pl.UInt32,
            "narrow": pl.UInt8,
            "nulls": pl.Null,
            "text": pl.String,
        },
    )
    q = frame.select(
        pl.col("receiver").fill_null(pl.col("narrow")),
        pl.col("nulls").fill_null(pl.col("text")),
        no_change=pl.col("receiver").fill_null(pl.lit(None)),
    )
    assert q.collect_schema() == {
        "receiver": pl.UInt32,
        "nulls": pl.String,
        "no_change": pl.UInt32,
    }
    assert q.collect().rows() == [(1, "a", 1), (3, "b", None)]
    for key in ("schema_records", "records"):
        receiver, nulls, no_change = shadow_report()[key]
        assert receiver["operation"] == nulls["operation"] == "fill_null"
        assert_typed(receiver, "UInt32")
        assert_typed(nulls, "String")
        assert_typed(no_change, "UInt32")


def test_fill_strategy_options_and_dtype_preservation(shadow_report):
    frame = pl.LazyFrame(
        {"n": [2, None, None, 5], "ok": [None, False, None, True]},
        schema={"n": pl.Int32, "ok": pl.Boolean},
    )
    n = pl.col("n")
    q = frame.select(
        forward=n.fill_null(strategy="forward", limit=1),
        backward=n.fill_null(strategy="backward", limit=1),
        mean=n.fill_null(strategy="mean"),
        min=n.fill_null(strategy="min"),
        max=n.fill_null(strategy="max"),
        zero=n.fill_null(strategy="zero"),
        one=pl.col("ok").fill_null(strategy="one"),
    )
    assert q.collect_schema() == {
        "forward": pl.Int32,
        "backward": pl.Int32,
        "mean": pl.Int32,
        "min": pl.Int32,
        "max": pl.Int32,
        "zero": pl.Int32,
        "one": pl.Boolean,
    }
    assert q.collect().to_dict(as_series=False) == {
        "forward": [2, 2, None, 5],
        "backward": [2, None, 5, 5],
        "mean": [2, 3, 3, 5],
        "min": [2, 2, 2, 5],
        "max": [2, 5, 5, 5],
        "zero": [2, 0, 0, 5],
        "one": [True, False, True, True],
    }
    for key in ("schema_records", "records"):
        records = shadow_report()[key]
        assert len(records) == 7
        for r in records:
            assert r["operation"] == "fill_null_with_strategy"
            name = r["output"]
            assert r["parameters"] == {
                "strategy": name,
                "limit": 1 if name in ("forward", "backward") else None,
            }
            assert_typed(r, "Boolean" if name == "one" else "Int32")


def test_unsupported_mixed_signs_and_dynamic_literals_can_succeed(shadow_report):
    frame = pl.LazyFrame(
        {"choose": [True, False], "s": [1, None], "u": [4, 5]},
        schema={"choose": pl.Boolean, "s": pl.Int8, "u": pl.UInt8},
    )
    q = frame.select(
        mixed=pl.when("choose").then("s").otherwise("u"),
        filled=pl.col("s").fill_null(7),
    )
    assert q.collect_schema() == {"mixed": pl.Int16, "filled": pl.Int8}
    assert q.collect().rows() == [(1, 1), (5, 7)]
    for key in ("schema_records", "records"):
        mixed, filled = shadow_report()[key]
        assert filled["inputs"][1] == {"int": "7"}
        for r in (mixed, filled):
            assert r["diagnostic_kind"] == "Unsupported"
            assert r["oracle"] is None


def test_fill_with_deprecated_receiver_promotion_stays_unresolved(shadow_report):
    frame = pl.LazyFrame(
        {"a": [1, None], "b": [200, 300]}, schema={"a": pl.Int8, "b": pl.Int16}
    )
    q = frame.select(pl.col("a").fill_null(pl.col("b")))
    with pytest.deprecated_call(match="will raise an error in 3.0"):
        result = q.collect()
    assert result.schema == {"a": pl.Int16}
    assert result["a"].to_list() == [1, 300]
    (record,) = shadow_report()["records"]
    assert record["diagnostic_kind"] == "Unsupported"
    assert record["oracle"] is None


def test_fill_shape_error_does_not_change_the_type_answer(shadow_report):
    frame = pl.LazyFrame({"s": [1, None]}, schema={"s": pl.Int16})
    q = frame.select(
        pl.col("s").fill_null(pl.lit(pl.Series([2, 3, 4], dtype=pl.Int16)))
    )
    assert q.collect_schema() == {"s": pl.Int16}
    with pytest.raises(pl.exceptions.ShapeError):
        q.collect()
    (record,) = shadow_report()["records"]
    assert record["phase"] == "planned" and record["actual"] is None
    assert_typed(record, "Int16")


def test_non_boolean_predicate_can_pass_schema_collection(shadow_report):
    frame = pl.LazyFrame({"bad": [1, 0], "a": [1, 2], "b": [3, 4]})
    q = frame.select(pl.when("bad").then("a").otherwise("b"))
    assert q.collect_schema() == {"a": pl.Int64}
    with pytest.raises(pl.exceptions.PolarsError, match=r"(?i)bool"):
        q.collect()
    (record,) = shadow_report()["schema_records"]
    assert record["diagnostic_kind"] == "Invalid"
    assert record["planned"] == "Int64" and record["oracle"] is None
