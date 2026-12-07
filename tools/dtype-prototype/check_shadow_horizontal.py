from decimal import Decimal

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


@pytest.mark.parametrize(
    ("expr", "operation", "metadata", "values"),
    [
        (pl.min_horizontal("a", "b"), "min_horizontal", "Int16", [1, 5]),
        (pl.max_horizontal("a", "b"), "max_horizontal", "Int16", [3, 5]),
        (pl.sum_horizontal("a", "b"), "sum_horizontal", "Int64", [4, 5]),
        (
            pl.sum_horizontal("a", "b", ignore_nulls=False),
            "sum_horizontal",
            "Int64",
            [4, None],
        ),
        (pl.mean_horizontal("a", "b"), "mean_horizontal", "Float64", [2.0, 5.0]),
        (
            pl.mean_horizontal("a", "b", ignore_nulls=False),
            "mean_horizontal",
            "Float64",
            [2.0, None],
        ),
    ],
)
def test_horizontal_reducers(shadow_report, expr, operation, metadata, values):
    q = pl.LazyFrame(
        {"a": [1, None], "b": [3, 5]}, schema={"a": pl.Int16, "b": pl.Int16}
    )
    result = q.select(out=expr).collect()
    assert result["out"].to_list() == values
    (r,) = shadow_report()["records"]
    assert r["operation"] == operation
    assert r["family"] == "horizontal"
    assert r["oracle"] == r["planned"] == r["actual"] == metadata
    assert r["plan_matches"] is r["actual_matches"] is True
    if operation in {"sum_horizontal", "mean_horizontal"}:
        assert r["parameters"]["ignore_nulls"] is (values[1] is not None)


def test_horizontal_decimal_scales(shadow_report):
    q = pl.LazyFrame(
        {"a": [Decimal("1.11")], "b": [Decimal("2.2")]},
        schema={"a": pl.Decimal(4, 2), "b": pl.Decimal(4, 1)},
    )
    result = q.select(
        minimum=pl.min_horizontal("a", "b"),
        maximum=pl.max_horizontal("b", "a"),
        total=pl.sum_horizontal("a", "b"),
    ).collect()
    assert result.to_dict(as_series=False) == {
        "minimum": [Decimal("1.11")],
        "maximum": [Decimal("2.20")],
        "total": [Decimal("3.31")],
    }
    records = {r["output"]: r for r in shadow_report()["records"]}
    assert records.keys() == {"minimum", "maximum", "total"}
    for output, r in records.items():
        precision = 38 if output == "total" else 5
        assert r["oracle"] == r["planned"] == r["actual"] == {"Decimal": [precision, 2]}


def test_horizontal_mean_keeps_float32(shadow_report):
    q = pl.LazyFrame(
        {"a": [2.0, None], "b": [4, 8]},
        schema={"a": pl.Float32, "b": pl.Int16},
    )
    result = q.select(out=pl.mean_horizontal("a", "b")).collect()
    assert result["out"].to_list() == [3.0, 8.0]
    (r,) = shadow_report()["records"]
    assert r["operation"] == "mean_horizontal"
    assert r["oracle"] == r["planned"] == r["actual"] == "Float32"


def test_named_struct_construction(shadow_report):
    q = pl.LazyFrame(
        {"quant": [2], "name": ["pear"]},
        schema={"quant": pl.Int16, "name": pl.String},
    )
    result = q.select(out=pl.struct(pl.col("name").alias("fruit"), "quant")).collect()
    assert result["out"].to_list() == [{"fruit": "pear", "quant": 2}]
    (r,) = shadow_report()["records"]
    assert r["operation"] == "as_struct"
    assert (
        r["oracle"]
        == r["planned"]
        == r["actual"]
        == {"Struct": [["fruit", "String"], ["quant", "Int16"]]}
    )


def test_cumulative_sum_keeps_common_width_and_input_names(shadow_report):
    q = pl.LazyFrame(
        {"a": [1], "b": [2], "c": [4]},
        schema={"a": pl.Int8, "b": pl.Int16, "c": pl.Int8},
    )
    result = q.select(
        pl.cum_sum_horizontal(pl.col("a").alias("first"), "b", "c")
    ).collect()
    assert result["cum_sum"].to_list() == [{"first": 1, "b": 3, "c": 7}]
    (r,) = shadow_report()["records"]
    assert r["operation"] == "cum_sum_horizontal"
    assert (
        r["oracle"]
        == r["planned"]
        == r["actual"]
        == {"Struct": [["first", "Int16"], ["b", "Int16"], ["c", "Int16"]]}
    )


def test_duplicate_struct_fields_rejected(shadow_report):
    q = pl.LazyFrame({"a": [1], "b": [2]}).select(
        out=pl.struct("a", pl.col("b").alias("a"))
    )
    with pytest.raises(pl.exceptions.DuplicateError, match="multiple fields with name"):
        q.collect_schema()
    (r,) = shadow_report()["schema_records"]
    assert r["operation"] == "as_struct"
    assert r["diagnostic_kind"] == "Invalid"
    assert r["diagnostic"] == "operand[1]: duplicate struct field name"
    assert r["oracle"] is r["planned"] is r["actual"] is None


def test_as_list_wraps_list_inputs_instead_of_extending(shadow_report):
    q = pl.LazyFrame(
        {"a": [[1, 2]], "b": [[3]]},
        schema={"a": pl.List(pl.Int16), "b": pl.List(pl.Int16)},
    )
    result = q.select(out=pl.list("a", "b")).collect()
    assert result["out"].to_list() == [[[1, 2], [3]]]
    (r,) = shadow_report()["records"]
    assert r["operation"] == "as_list"
    assert r["oracle"] == r["planned"] == r["actual"] == {"List": "List(Int16)"}


def test_concat_expr_stacks_values(shadow_report):
    q = pl.LazyFrame({"a": [1, 2], "b": [3, 4]}, schema={"a": pl.Int16, "b": pl.Int32})
    result = q.select(out=pl.concat([pl.col("a"), pl.col("b")], rechunk=True)).collect()
    assert result["out"].to_list() == [1, 2, 3, 4]
    (r,) = shadow_report()["records"]
    assert r["operation"] == "concat_expr"
    assert r["parameters"] == {"rechunk": True}
    assert r["oracle"] == r["planned"] == r["actual"] == "Int32"


def test_horizontal_literal_coercion_remains_a_gap(shadow_report):
    q = pl.LazyFrame({"a": [2]}, schema={"a": pl.Int16}).select(
        out=pl.sum_horizontal("a", pl.lit(1))
    )
    assert q.collect()["out"].to_list() == [3]
    (r,) = shadow_report()["records"]
    assert r["operation"] == "sum_horizontal"
    assert r["inputs"][1] == {"int": "1"}
    assert r["diagnostic_kind"] == "Unsupported"
    assert r["oracle"] is None
