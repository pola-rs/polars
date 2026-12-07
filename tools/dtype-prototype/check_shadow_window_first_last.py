import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


@pytest.mark.parametrize("simplify", [True, False])
def test_original_first_last_after_sort_and_sort_by(shadow_report, simplify):
    lf = pl.LazyFrame(
        {
            "g": [1, 2, 1, 2, 1],
            "x": [30, 8, 10, 6, 20],
            "k": [0, 0, 1, 1, 1],
            "label": ["z", "z", "b", "b", "a"],
        },
        schema={"g": pl.Int8, "x": pl.Int16, "k": pl.Int8, "label": pl.String},
    )
    x = pl.col("x")
    ordered = x.sort_by("k", "label")
    q = lf.select(
        first=x.sort().first().over("g"),
        last=x.sort().last().over("g"),
        by_first=ordered.first().over("g"),
        by_last=ordered.last().over("g"),
    )
    schema = dict.fromkeys(("first", "last", "by_first", "by_last"), pl.Int16)
    assert q.collect_schema() == schema
    out = q.collect(optimizations=pl.QueryOptFlags(simplify_expression=simplify))
    assert out.schema == schema
    assert out.rows() == [
        (10, 30, 30, 10),
        (6, 8, 8, 6),
        (10, 30, 30, 10),
        (6, 8, 8, 6),
        (10, 30, 30, 10),
    ]

    report = shadow_report()
    for lane in ("schema_records", "records"):
        roots = report[lane]
        assert [r["output"] for r in roots] == list(schema)
        for r, reduce, selection in zip(
            roots,
            ("first", "last") * 2,
            ("sort", "sort", "sort_by", "sort_by"),
            strict=True,
        ):
            child = _assert_scalar_window(r, reduce, selection, "Int16")
            inputs = [{"column": "x", "dtype": "Int16"}]
            if selection == "sort_by":
                inputs += [
                    {"column": "k", "dtype": "Int8"},
                    {"column": "label", "dtype": "String"},
                ]
            assert child["inputs"] == inputs


def test_first_last_of_variable_length_filtered_rows_are_scalar(shadow_report):
    lf = pl.LazyFrame(
        {
            "g": [1, 2, 1, 2, 1],
            "x": [30, 8, 10, 6, 20],
            "keep": [True, False, None, False, True],
        },
        schema={"g": pl.Int8, "x": pl.Int16, "keep": pl.Boolean},
    )
    x = pl.col("x")
    filtered = x.filter(pl.col("keep"))
    sorted_filtered = x.filter(pl.col("g") != 2).sort(descending=True)
    q = lf.with_columns(
        first=filtered.first().over("g"),
        last=filtered.last().over("g"),
        sorted_last=sorted_filtered.last().over("g"),
    )
    assert q.collect_schema() == {
        "g": pl.Int8,
        "x": pl.Int16,
        "keep": pl.Boolean,
        "first": pl.Int16,
        "last": pl.Int16,
        "sorted_last": pl.Int16,
    }
    out = q.collect()
    assert [row[3:] for row in out.rows()] == [
        (30, 20, 10),
        (None, None, None),
        (30, 20, 10),
        (None, None, None),
        (30, 20, 10),
    ]
    report = shadow_report()
    for lane in ("schema_records", "records"):
        first, last, sorted_last = report[lane]
        assert all(r["scope"] == "with_columns" for r in (first, last, sorted_last))
        for record, reduce in ((first, "first"), (last, "last")):
            child = _assert_scalar_window(record, reduce, "filter", "Int16")
            predicate = child["inputs"][1]
            assert predicate == {"column": "keep", "dtype": "Boolean"}
        (child,) = _assert_scalar_window(sorted_last, "last", "sort", "Int16")["inputs"]
        assert child["operation"] == "filter" and child["oracle"] == "Int16"
        predicate = child["inputs"][1]
        assert predicate["operation"] == "!=" and predicate["oracle"] == "Boolean"
        assert predicate["inputs"] == [{"column": "g", "dtype": "Int8"}, {"int": "2"}]


def _assert_scalar_window(record, reduce, selection, leaf_dtype):
    assert record["source_path"] == "Expr.Over" and record["operation"] == "over"
    assert record["parameters"]["mapping"] == "groups_to_rows"
    assert record["parameters"]["payload_shape"] == "scalar"
    assert record["oracle"] == record["planned"] == leaf_dtype
    assert record["plan_matches"] is True and record["diagnostic_kind"] is None
    if record["source"] == "collect":
        assert record["actual"] == leaf_dtype and record["actual_matches"] is True
    payload, partition = record["inputs"]
    assert partition == {"column": "g", "dtype": "Int8"}
    assert payload["operation"] == f"agg.{reduce}" and payload["oracle"] == leaf_dtype
    (child,) = payload["inputs"]
    assert child["operation"] == selection and child["oracle"] == leaf_dtype
    return child


def test_window_first_last_uses_scalar_join_without_opening_other_shapes(
    shadow_report,
):
    lf = pl.LazyFrame({"g": [1, 1, 2], "x": [3, 5, 6], "keep": [False, True, False]})
    x = pl.col("x")
    q = lf.select(
        variable=x.filter(pl.col("keep")).over("g", mapping_strategy="join"),
        computed_key=x.sort_by(-x).first().over("g"),
        scalar_join=x.sort().last().over("g", mapping_strategy="join"),
    )
    assert q.collect_schema() == {
        "variable": pl.List(pl.Int64),
        "computed_key": pl.Int64,
        "scalar_join": pl.Int64,
    }
    assert q.collect()["scalar_join"].to_list() == [5, 5, 6]
    report = shadow_report()
    variable, computed, joined = report["schema_records"]
    for r in (variable, computed):
        assert r["source_path"] == "Expr.Over"
        assert r["inputs"][0]["oracle"] == "Int64"
        assert r["diagnostic_kind"] == "Unsupported"
        assert r["oracle"] is r["plan_matches"] is None
    assert variable["inputs"][0]["operation"] == "filter"
    assert computed["inputs"][0]["inputs"][0]["operation"] == "sort_by"
    assert variable["parameters"]["payload_shape"] is None
    assert computed["parameters"]["payload_shape"] is None
    assert joined["parameters"]["payload_shape"] == "scalar"
    assert joined["oracle"] == joined["planned"] == "Int64"
    assert joined["plan_matches"] is True
    assert report["records"][2]["actual_matches"] is True
