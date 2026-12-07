import pytest
from dtype_shadow import shadow_report as shadow_report

import polars as pl


def test_covariance_shadow_attribution(shadow_report):
    lf = pl.LazyFrame(
        {"g": [0, 0], "a": [1.0, 2.0], "b": [3.0, 4.0]},
        schema_overrides={"a": pl.Float32},
    )
    q = lf.group_by("g").agg(
        pl.cov("b", "a").alias("wide"),
        pl.cov("b", "a").implode().alias("packed"),
        pl.cov("a", "a", ddof=0).alias("narrow"),
    )
    q.collect_schema()
    result = q.collect()
    # A later collect reuses an output name but does not return the covariance.
    lf.select(wide=pl.cov("a", "b")).select(pl.col("wide").cast(pl.String)).collect()
    report = shadow_report()

    assert result.schema["packed"] == pl.List(pl.Float64)
    assert report["collects"] == 2
    records = [r for r in report["records"] if r["operation"] == "cov"]
    assert len(records) == 2
    (downstream,) = (r for r in report["records"] if r["query"] == 2)
    assert downstream["operation"] == "cast" and downstream["input_steps"] == ["Select"]
    by_name = {r["output"]: r for r in records}
    for name, inputs, ddof, dtype in (
        ("wide", [("b", "Float64"), ("a", "Float32")], 1, "Float64"),
        ("narrow", [("a", "Float32"), ("a", "Float32")], 0, "Float32"),
    ):
        record = by_name[name]
        assert record["query"] == 1
        assert record["scope"] == "group_by"
        assert record["operation"] == "cov"
        assert record["inputs"] == [{"column": col, "dtype": dt} for col, dt in inputs]
        assert record["ddof"] == ddof
        assert record["oracle"] == record["planned"] == record["actual"] == dtype


def test_failed_collect_has_no_actual_covariance(shadow_report):
    lf = pl.LazyFrame({"a": [1.0, 2.0], "bad": ["bad", "data"]})
    cov = pl.cov("a", "a")
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        lf.select(cov, "absent").collect()
    with pytest.raises(pl.exceptions.InvalidOperationError):
        lf.select(cov, pl.col("bad").cast(pl.Int64)).collect()

    records = shadow_report()["records"]
    assert [
        (r["query"], r["phase"], r["oracle"], r["planned"], r["actual"])
        for r in records
        if r["operation"] == "cov"
    ] == [
        (1, "planning", "Float64", None, None),
        (2, "planned", "Float64", "Float64", None),
    ]
    (cast,) = (r for r in records if r["operation"] == "cast")
    assert (cast["query"], cast["phase"], cast["oracle"], cast["actual"]) == (
        2,
        "planned",
        "Int64",
        None,
    )
