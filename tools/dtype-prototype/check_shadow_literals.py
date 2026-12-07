import pytest
from dtype_shadow import shadow_report as shadow_report

import polars as pl


@pytest.mark.parametrize("value", [255, 256, -1, 700])
def test_original_typed_concat(shadow_report, value):
    lf = pl.LazyFrame({"x": [1]}, schema={"x": pl.UInt8})
    result = lf.select(pl.concat_list("x", pl.lit(value, pl.Int32))).collect()
    assert result.to_dict(as_series=False) == {"x": [[1, value]]}
    report = shadow_report()
    assert report["collects"] == 1
    assert len(report["records"]) == 1, "typed concat_list root was not observed"
    (record,) = report["records"]
    assert record["operation"] == "concat_list"
    assert record["output"] == "x"
    assert record["inputs"] == [{"column": "x", "dtype": "UInt8"}, {"typed": "Int32"}]
    assert record["oracle"] == record["planned"] == record["actual"] == "List(Int32)"


@pytest.mark.parametrize(
    ("value", "element"),
    [(255, "UInt8"), (256, "UInt16"), (-1, "Int16"), (700, "UInt16")],
)
def test_original_dynamic_concat(shadow_report, value, element):
    lf = pl.LazyFrame({"x": [1]}, schema={"x": pl.UInt8})
    result = lf.select(out=pl.concat_list("x", pl.lit(value))).collect()
    assert result.to_dict(as_series=False) == {"out": [[1, value]]}
    (record,) = shadow_report()["records"]
    assert record["inputs"] == [{"column": "x", "dtype": "UInt8"}, {"int": str(value)}]
    assert record["oracle"] == record["planned"] == f"List({element})"
    assert record["actual"] == "List(Int32)"  # #31298


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("typed", [False, True])
def test_original_division_and_parent_cast(shadow_report, typed, reverse):
    lf = pl.LazyFrame({"f": [3.0]}, schema={"f": pl.Float32})
    arg = pl.lit(1, pl.Int32) if typed else pl.lit(1)
    child = arg / pl.col("f") if reverse else pl.col("f") / arg
    result = lf.select(child, parent=child.cast(pl.Float64)).collect()
    name = "literal" if reverse else "f"
    expected_value = (1 / 3 if typed else 0.3333333432674408) if reverse else 3.0
    assert result[name].to_list() == result["parent"].to_list() == [expected_value]
    assert result.schema["parent"] == pl.Float64
    report = shadow_report()
    assert report["collects"] == 1
    record, cast = report["records"]
    assert cast["operation"] == "cast" and cast["output"] == "parent"
    assert cast["inputs"][0]["operation"] == "truediv"
    assert cast["oracle"] == "Float64" and cast["actual_matches"] is True
    assert (record["operation"], record["output"]) == ("truediv", name)
    inputs = [
        {"column": "f", "dtype": "Float32"},
        {"typed": "Int32"} if typed else {"int": "1"},
    ]
    assert record["inputs"] == (inputs[::-1] if reverse else inputs)
    expected = "Float64" if typed else "Float32"
    assert record["oracle"] == record["planned"] == record["actual"] == expected


def test_i128_identity_survives_float_division(shadow_report):
    value = 2**80 + 1
    result = (
        pl.LazyFrame({"f": [1.0]}, schema={"f": pl.Float32})
        .select(pl.lit(value) / pl.col("f"))
        .collect()
    )
    assert result["literal"].to_list() == [2**80]
    (record,) = shadow_report()["records"]
    assert record["inputs"][0] == {"int": str(value)}
    assert record["oracle"] == record["planned"] == record["actual"] == "Float32"


def test_original_float_divided_by_float32(shadow_report):
    q = pl.LazyFrame({"flt": [3.0]}, schema={"flt": pl.Float32}).select(
        (1.5 / pl.col("flt")).alias("flt")
    )
    result = q.collect()["flt"]
    assert result.dtype == pl.Float32 and result.item() == 0.5
    (record,) = shadow_report()["records"]
    assert record["inputs"] == [{"float": "1.5"}, {"column": "flt", "dtype": "Float32"}]
    assert record["planned"] == "Float64" and record["actual"] == "Float32"
    assert record["oracle"] == "Float32" and record["plan_actual_matches"] is False


@pytest.mark.parametrize(
    ("a", "b", "actual", "value"), [(300, -1, pl.UInt16, 300), (-300, 301, pl.UInt8, 2)]
)
def test_unsettled_fold_31386(shadow_report, a, b, actual, value):
    lf = pl.LazyFrame({"x": [1]}, schema={"x": pl.UInt8})
    expr = pl.col("x") + (pl.lit(a) + pl.lit(b))
    assert lf.select(expr).collect_schema() == {"x": pl.Int16}
    result = lf.select(expr).collect()
    assert result.schema == {"x": actual}
    assert result["x"].to_list() == [value]
    (record,) = shadow_report()["records"]
    assert record["operation"] == "add"
    assert record["inputs"] == [
        {"column": "x", "dtype": "UInt8"},
        {"add": [{"int": str(a)}, {"int": str(b)}]},
    ]
    assert record["oracle"] is None
    assert record["diagnostic_kind"] == "Unsupported"
    assert "#31386" in record["diagnostic"]
    assert record["planned"] == "Int16"
    assert record["actual"] == str(actual)


def test_opaque_operands_are_not_int_literals(shadow_report):
    lf = pl.LazyFrame({"x": [2]}, schema={"x": pl.Int32})
    udf_calls = []

    def twice(series):
        udf_calls.append(1)
        return series * 2

    udf = pl.col("x").map_batches(twice, return_dtype=pl.Int32)
    result = lf.select(
        unknown=pl.lit(1) / udf,
        float_literal=pl.col("x") / pl.lit(2.0),
        sequence=pl.concat_list("x", pl.lit(pl.Series([2], dtype=pl.Int32))),
    ).collect()
    assert result.to_dict(as_series=False) == {
        "unknown": [0.25],
        "float_literal": [1.0],
        "sequence": [[2, 2]],
    }
    assert len(udf_calls) == 1
    records = shadow_report()["records"]
    assert {r["output"] for r in records} == {"unknown", "float_literal", "sequence"}
    for r in records:
        if r["output"] == "sequence":
            assert r["inputs"][1] == {"series": "Int32"}
            assert r["oracle"] == "List(Int32)" and r["actual_matches"] is True
        else:
            assert r["oracle"] is None
            assert r["diagnostic_kind"] == "Unsupported"
