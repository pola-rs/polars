from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal

import polars as pl
import pytest
from dtype_shadow import classify
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414
from polars.functions.lazy import _row_encode


def _mask_query(lf, expr):
    return lf.select(missing=expr.is_null(), present=expr.is_not_null())


def _assert_masks(df, missing):
    assert df.schema == {"missing": pl.Boolean, "present": pl.Boolean}
    assert df.to_dict(as_series=False) == {
        "missing": missing,
        "present": [not value for value in missing],
    }


def _assert_mask_records(report, original_operand, *, gap=False, query=None):
    if query is None:
        query = report["collects"]
    records = [r for r in report["records"] if r["query"] == query]
    assert len(records) == 2
    by_name = {r["output"]: r for r in records}
    for alias, variant in (("missing", "IsNull"), ("present", "IsNotNull")):
        r = by_name[alias]
        assert r["source_path"] == f"Expr.Function.Boolean.{variant}"
        assert r["family"] == "boolean"
        assert r["inputs"] == [original_operand]
        assert r["planned"] == r["actual"] == "Boolean"
        assert r["plan_actual_matches"] is True
        if gap:
            assert r["diagnostic_kind"] == "Unsupported"
            assert r["oracle"] is None
        else:
            assert r["diagnostic_kind"] is None
            assert r["oracle"] == "Boolean"
            assert r["plan_matches"] is r["actual_matches"] is True


def _index_metadata():
    return {pl.UInt32: "UInt32", pl.UInt64: "UInt64"}[pl.get_index_type()]


@pytest.mark.parametrize(
    ("dtype", "values", "metadata"),
    [
        pytest.param(pl.Null, [None, None], "Null", id="null-constructor"),
        pytest.param(pl.Boolean, [False, None, True], "Boolean", id="boolean"),
        pytest.param(pl.Int8, [-128, None, 0], "Int8", id="narrow-signed"),
        pytest.param(pl.UInt128, [2**127, None, 0], "UInt128", id="wide-unsigned"),
        pytest.param(pl.Float16, [float("nan"), None, 0.0], "Float16", id="half"),
        pytest.param(pl.Float64, [float("inf"), None, -1.0], "Float64", id="double"),
        pytest.param(
            pl.Decimal(4, 2), [Decimal("0.00"), None], {"Decimal": [4, 2]}, id="decimal"
        ),
        pytest.param(pl.String, ["", None, "x"], "String", id="utf8"),
        pytest.param(pl.Binary, [b"", None, b"\x00"], "Binary", id="binary"),
        pytest.param(pl.Date, [date(1970, 1, 1), None], "Date", id="date"),
        pytest.param(pl.Time, [time(0), None], "Time", id="time"),
        pytest.param(
            pl.Duration("ns"),
            [timedelta(days=-1), None],
            {"Duration": "ns"},
            id="duration",
        ),
        pytest.param(
            pl.Datetime("ms"),
            [datetime(1970, 1, 1), None],
            {"Datetime": ["ms", None]},
            id="datetime-naive",
        ),
        pytest.param(
            pl.Datetime("us", "UTC"),
            [datetime(1970, 1, 1, tzinfo=UTC), None],
            {"Datetime": ["us", "UTC"]},
            id="datetime-zoned",
        ),
        pytest.param(
            pl.List(pl.List(pl.Int16)),
            [[[None]], [None], [], None],
            {"List": "List(Int16)"},
            id="list-of-lists",
        ),
        pytest.param(
            pl.Array(pl.Int16, 2),
            [[None, None], None, [1, 2]],
            {"Array": ["Int16", 2]},
            id="fixed-array",
        ),
        pytest.param(
            pl.Struct({"name": pl.String, "n": pl.Int16}),
            [{"name": None, "n": None}, None, {"name": "x", "n": None}],
            {"Struct": [["name", "String"], ["n", "Int16"]]},
            id="struct-with-null-children",
        ),
        pytest.param(
            pl.Enum(["high", "low"]),
            ["low", None, "high"],
            {"Enum": ["high", "low"]},
            id="frozen-enum",
        ),
        pytest.param(
            pl.Categorical(pl.Categories("C37-labels", "dtype-shadow", pl.UInt16)),
            ["", None, "x"],
            {"Categorical": ["C37-labels", "dtype-shadow", "u16"]},
            id="live-category-domain",
        ),
        pytest.param(
            pl.Map(pl.String, pl.Int16),
            [{"a": None}, None, {}],
            {"Map": ["String", "Int16"]},
            id="map-with-null-value",
        ),
    ],
)
def test_concrete_column_validity(shadow_report, dtype, values, metadata):
    lf = pl.LazyFrame({"x": values}, schema={"x": dtype})
    _assert_masks(_mask_query(lf, pl.col("x")).collect(), [v is None for v in values])
    _assert_mask_records(shadow_report(), {"column": "x", "dtype": metadata})


def test_binary_offset_via_explicit_storage_producer(shadow_report):
    encoded = (
        pl.LazyFrame({"s": ["", None]})
        .select(x=_row_encode(["s"], output="binary_offset", propagate_nulls=True))
        .collect()
    )
    _assert_masks(_mask_query(encoded.lazy(), pl.col("x")).collect(), [False, True])
    _assert_mask_records(shadow_report(), {"column": "x", "dtype": "BinaryOffset"})


@pytest.mark.parametrize(
    ("expr", "mask", "operand", "gap"),
    [
        pytest.param(pl.lit(None), [True], {"typed": "Null"}, False, id="null-scalar"),
        pytest.param(
            pl.lit(""), [False], {"typed": "String"}, False, id="string-scalar"
        ),
        pytest.param(pl.lit(-2), [False], {"int": "-2"}, False, id="dynamic-integer"),
        pytest.param(
            pl.lit(1.5), [False], {"float": "1.5"}, True, id="dynamic-float-gap"
        ),
        pytest.param(
            pl.lit(pl.Series([float("nan"), None], dtype=pl.Float32)),
            [False, True],
            {"series": "Float32"},
            False,
            id="typed-series",
        ),
    ],
)
def test_original_literal_source(shadow_report, expr, mask, operand, gap):
    lf = pl.LazyFrame({"unused": [0]})
    _assert_masks(_mask_query(lf, expr).collect(), mask)
    _assert_mask_records(shadow_report(), operand, gap=gap)


def test_object_validity_is_real_but_not_in_the_independent_domain(shadow_report):
    lf = pl.LazyFrame({"x": pl.Series([1, None], dtype=pl.Object)})
    _assert_masks(_mask_query(lf, pl.col("x")).collect(), [False, True])
    _assert_mask_records(shadow_report(), {"column": "x", "dtype": "Object"}, gap=True)


def test_no_null_and_empty_validity_paths(shadow_report):
    for values, expected in (([0.0, float("nan")], [False, False]), ([], [])):
        lf = pl.LazyFrame({"x": values}, schema={"x": pl.Float32})
        _assert_masks(_mask_query(lf, pl.col("x")).collect(), expected)
    report = shadow_report()
    assert report["collects"] == 2
    for query in (1, 2):
        _assert_mask_records(report, {"column": "x", "dtype": "Float32"}, query=query)


def _nested_frame():
    return pl.LazyFrame(
        {"g": [1, 1, 2], "x": [[], None, [None]]},
        schema={"g": pl.Int16, "x": pl.List(pl.Int16)},
    )


def test_group_counts_and_packaged_mask_agree_on_outer_validity(shadow_report):
    x = pl.col("x")
    q = (
        _nested_frame()
        .group_by("g", maintain_order=True)
        .agg(missing=x.is_null(), present=x.count(), width=x.len(), rows=pl.len())
    )
    assert q.collect().to_dict(as_series=False) == {
        "g": [1, 2],
        "missing": [[False, True], [False]],
        "present": [1, 1],
        "width": [2, 1],
        "rows": [2, 1],
    }
    records = {r["output"]: r for r in shadow_report()["records"]}
    mask = records.pop("missing")
    assert mask["source_path"] == "Expr.Function.Boolean.IsNull"
    assert mask["scope"] == "group_by"
    assert mask["comparison"] == "group_output"
    assert mask["oracle"] == "Boolean"
    assert mask["group_output_oracle"] == mask["planned"] == mask["actual"]
    assert mask["actual"] == {"List": "Boolean"}
    assert mask["plan_matches"] is mask["actual_matches"] is True
    counts = classify(mask)
    assert counts["group-output-three-way"] == 1
    assert counts["three-way"] == 0

    assert records.keys() == {"present", "width", "rows"}
    for name in ("present", "width"):
        r = records[name]
        assert r["source_path"] == "Expr.Agg.Count"
        assert r["parameters"] == {"include_nulls": name == "width"}
        assert r["inputs"] == [{"column": "x", "dtype": "List(Int16)"}]
    assert records["rows"]["source_path"] == "Expr.Len"
    assert records["rows"]["inputs"] == []
    for r in records.values():
        assert r["scope"] == "group_by"
        assert r["oracle"] == r["planned"] == r["actual"] == _index_metadata()
        assert classify(r)["three-way"] == 1


def test_window_counts_and_rowwise_masks_are_separate_placement_cases(shadow_report):
    x = pl.col("x")
    q = _nested_frame().select(
        present=x.count().over("g"),
        missing=x.is_null().over("g"),
        joined=x.is_not_null().over("g", mapping_strategy="join"),
    )
    assert q.collect().to_dict(as_series=False) == {
        "present": [1, 1, 1],
        "missing": [False, True, False],
        "joined": [[True, False], [True, False], [True]],
    }
    records = {r["output"]: r for r in shadow_report()["records"]}
    assert records.keys() == {"present", "missing", "joined"}
    for r in records.values():
        assert r["source_path"] == "Expr.Over"
    r = records["present"]
    assert r["oracle"] == r["planned"] == r["actual"] == _index_metadata()
    for output, metadata in (("missing", "Boolean"), ("joined", {"List": "Boolean"})):
        r = records[output]
        assert r["diagnostic_kind"] == "Unsupported"
        assert r["oracle"] is None
        assert r["planned"] == r["actual"] == metadata
        assert r["inputs"][0]["oracle"] == "Boolean"
