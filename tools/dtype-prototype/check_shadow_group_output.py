import polars as pl
import pytest
from dtype_shadow import classify
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def _assert_group_comparison(record, path, intrinsic, packaged):
    assert record["source_path"] == path
    assert record["scope"] == "group_by"
    assert record["comparison"] == "group_output"
    assert record["oracle"] == intrinsic
    assert (
        record["group_output_oracle"]
        == record["planned"]
        == record["actual"]
        == packaged
    )
    assert record["diagnostic_kind"] is None
    assert record["plan_matches"] is record["actual_matches"] is True
    counts = classify(record)
    assert counts["group-output-three-way"] == 1
    assert counts["three-way"] == 0


def test_group_root_agreement_is_on_the_packaged_output(shadow_report):
    lf = pl.LazyFrame(
        {"g": [1, 1, 2], "x": [[1], None, [None]], "n": [1, None, -4]},
        schema={"g": pl.Int16, "x": pl.List(pl.Int16), "n": pl.Int16},
    )
    x = pl.col("x")
    assert lf.select(out=x.is_null()).collect()["out"].to_list() == [False, True, False]

    q = lf.group_by(pl.col("g").alias("key"), maintain_order=True).agg(
        missing=x.alias("payload").is_null(),
        present=x.is_not_null(),
        opposite=-pl.col("n"),
        backwards=x.reverse(),
        computed=x.reverse().is_null(),
        rows=pl.len(),
    )
    assert q.collect().to_dict(as_series=False) == {
        "key": [1, 2],
        "missing": [[False, True], [False]],
        "present": [[True, False], [True]],
        "opposite": [[-1, None], [4]],
        "backwards": [[None, [1]], [[None]]],
        "computed": [[True, False], [False]],
        "rows": [2, 1],
    }

    report = shadow_report()
    (standalone,) = [r for r in report["records"] if r["scope"] == "select"]
    assert standalone["source_path"] == "Expr.Function.Boolean.IsNull"
    assert (
        standalone["oracle"]
        == standalone["planned"]
        == standalone["actual"]
        == "Boolean"
    )
    assert "group_output_oracle" not in standalone
    assert classify(standalone)["three-way"] == 1
    assert classify(standalone)["group-output-three-way"] == 0

    records = {r["output"]: r for r in report["records"] if r["scope"] == "group_by"}
    assert records.keys() == {"missing", "present", "opposite", "backwards", "rows"}
    for alias, variant in (("missing", "IsNull"), ("present", "IsNotNull")):
        _assert_group_comparison(
            records[alias],
            f"Expr.Function.Boolean.{variant}",
            "Boolean",
            {"List": "Boolean"},
        )
    assert records["missing"]["inputs"] == [
        {"column": "x", "dtype": "List(Int16)", "aliases": ["payload"]}
    ]
    _assert_group_comparison(
        records["opposite"], "Expr.Function.Negate", "Int16", "List(Int16)"
    )
    _assert_group_comparison(
        records["backwards"],
        "Expr.Function.Reverse",
        "List(Int16)",
        {"List": "List(Int16)"},
    )

    count = records["rows"]
    expected_index = {pl.UInt32: "UInt32", pl.UInt64: "UInt64"}[pl.get_index_type()]
    assert count["source_path"] == "Expr.Len"
    assert count["oracle"] == count["planned"] == count["actual"] == expected_index
    assert "group_output_oracle" not in count
    assert classify(count)["three-way"] == 1
    assert classify(count)["group-output-three-way"] == 0


def test_aggregation_alias_matching_a_key_is_not_compared(shadow_report):
    q = (
        pl.LazyFrame({"g": [1, 1], "x": [2, None]})
        .group_by(pl.col("g").alias("same"))
        .agg(same=pl.col("x").is_null(), rows=pl.len())
    )
    with pytest.raises(pl.exceptions.DuplicateError, match="same"):
        q.collect_schema()
    (control,) = shadow_report()["schema_records"]
    assert control["output"] == "rows"
    assert control["source_path"] == "Expr.Len"
    assert control["phase"] == "planning"


def test_aggregation_with_unproved_key_origin_is_not_compared(shadow_report):
    q = (
        pl.LazyFrame({"g": [None, 1, 1], "x": [2, None, 4]})
        .group_by(pl.col("g").is_not_null().alias("key"), maintain_order=True)
        .agg(out=pl.col("x").is_null(), rows=pl.len())
    )
    assert q.collect().to_dict(as_series=False) == {
        "key": [False, True],
        "out": [[False], [True, False]],
        "rows": [1, 2],
    }
    (control,) = shadow_report()["records"]
    assert control["output"] == "rows"
    assert control["source_path"] == "Expr.Len"
    assert control["actual_matches"] is True
