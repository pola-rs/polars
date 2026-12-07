import polars as pl
import polars.selectors as cs
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def assert_expansion(report, expected, operation, source_path):
    for kind in ("schema_records", "records"):
        records = report[kind]
        assert [(r["output"], r["oracle"]) for r in records] == list(expected.items())
        for i, r in enumerate(records):
            assert r["root_index"] == 0
            assert r["root_count"] == 1
            assert r["expansion_index"] == i
            assert r["operation"] == operation
            assert r["source_path"] == source_path
            assert r["aliases"] == []
            assert r["inputs"][0]["column"] == r["output"]
            assert r["diagnostic_kind"] is None
            assert r["plan_matches"] is True
            if kind == "records":
                assert r["actual_matches"] is True


def assert_not_expanded(report):
    for kind in ("schema_records", "records"):
        assert all(r.get("expansion_index") is None for r in report[kind])


def test_wildcard_sum_observes_each_original_field_in_schema_order(shadow_report):
    q = pl.LazyFrame(
        {"small": [1, 2], "count": [True, False], "other": [1.5, 2.0]},
        schema={"small": pl.Int16, "count": pl.Boolean, "other": pl.Float32},
    ).select(pl.all().sum())
    idx = pl.get_index_type()
    idx_label = "UInt32" if idx == pl.UInt32 else "UInt64"
    assert q.collect_schema() == {"small": pl.Int64, "count": idx, "other": pl.Float32}
    out = q.collect()
    assert out.columns == ["small", "count", "other"]
    assert out.row(0) == (3, 1, 3.5)
    assert_expansion(
        shadow_report(),
        {"small": "Int64", "count": idx_label, "other": "Float32"},
        "agg.sum",
        "Expr.Agg.Sum",
    )


def test_names_resolve_in_requested_order_and_share_unary_rule(shadow_report):
    q = pl.LazyFrame({"a": [[1], None], "b": [None, "s"]}).select(
        cs.by_name("b", "a").is_null()
    )
    assert q.collect_schema() == {"b": pl.Boolean, "a": pl.Boolean}
    out = q.collect()
    assert out.columns == ["b", "a"]
    assert out.to_dict(as_series=False) == {"b": [True, False], "a": [False, True]}
    report = shadow_report()
    assert_expansion(
        report,
        {"b": "Boolean", "a": "Boolean"},
        "is_null",
        "Expr.Function.Boolean.IsNull",
    )
    assert report["records"][1]["inputs"][0]["dtype"] == "List(Int64)"


def test_wildcard_aggregate_uses_same_nested_inference(shadow_report):
    q = pl.LazyFrame(
        {"a": [[1, 2], [3, 4]], "b": [1, 2]},
        schema={"a": pl.Array(pl.Int16, 2), "b": pl.Int32},
    ).select(pl.all().implode())
    assert q.collect_schema() == {
        "a": pl.List(pl.Array(pl.Int16, 2)),
        "b": pl.List(pl.Int32),
    }
    assert q.collect().to_dict(as_series=False) == {
        "a": [[[1, 2], [3, 4]]],
        "b": [[1, 2]],
    }
    assert_expansion(
        shadow_report(),
        {"a": {"List": {"Array": ["Int16", 2]}}, "b": "List(Int32)"},
        "agg.implode",
        "Expr.Agg.Implode",
    )


def test_invalid_operand_is_attributed_to_only_its_expanded_field(shadow_report):
    q = pl.LazyFrame({"a": [1, 2], "b": ["x", "y"]}).select(pl.all().sum())
    with pytest.raises(pl.exceptions.InvalidOperationError):
        q.collect_schema()
    valid, invalid = shadow_report()["schema_records"]
    assert (valid["output"], valid["expansion_index"], valid["oracle"]) == (
        "a",
        0,
        "Int64",
    )
    assert (invalid["output"], invalid["expansion_index"]) == ("b", 1)
    assert invalid["diagnostic_kind"] == "Invalid" and invalid["oracle"] is None


def test_empty_expansion_has_no_synthetic_record(shadow_report):
    q = pl.LazyFrame().select(pl.all().sum())
    assert q.collect_schema() == {}
    assert q.collect().width == 0
    report = shadow_report()
    assert not report["schema_records"]
    assert not report["records"]


@pytest.mark.parametrize(
    "expr",
    [
        pl.all(),
        pl.col("^x.*$").sum(),
        pl.all() + pl.col("x1"),
        pl.all().drop_nulls().sum(),
    ],
)
def test_unsupported_selection_forms_keep_existing_observer_path(shadow_report, expr):
    q = pl.LazyFrame({"x1": [1, 2], "x2": [3, 4]}).select(expr)
    assert q.collect_schema().names() == ["x1", "x2"]
    assert q.collect().columns == ["x1", "x2"]
    assert_not_expanded(shadow_report())


@pytest.mark.parametrize(
    ("exprs", "error"),
    [
        ([pl.all().sum().alias("total")], pl.exceptions.DuplicateError),
        ([pl.all().sum(), pl.col("x1").sum()], pl.exceptions.DuplicateError),
        ([pl.col("x1", "absent").sum()], pl.exceptions.ColumnNotFoundError),
    ],
)
def test_ambiguous_missing_or_aliased_names_are_not_expanded(
    shadow_report, exprs, error
):
    q = pl.LazyFrame({"x1": [1, 2], "x2": [3, 4]}).select(*exprs)
    with pytest.raises(error):
        q.collect()
    assert_not_expanded(shadow_report())


def test_duplicate_explicit_names_are_left_to_native_selection(shadow_report):
    q = pl.LazyFrame({"x": [1, 2]}).select(cs.by_name("x", "x").sum())
    assert q.collect_schema() == {"x": pl.Int64}
    assert q.collect()["x"].to_list() == [3]
    assert_not_expanded(shadow_report())


@pytest.mark.parametrize(
    "columns",
    [
        {f"x{i}": [i] for i in range(33)},
        {"x" * (16 * 1024 + 1): [1]},
    ],
    ids=["output_limit", "metadata_limit"],
)
def test_budget_does_not_claim_partial_expansion(shadow_report, columns):
    q = pl.LazyFrame(columns).select(pl.all().sum())
    assert q.collect_schema().names() == list(columns)
    assert q.collect().columns == list(columns)
    assert_not_expanded(shadow_report())


def test_grouped_wildcard_exclusions_are_not_shadow_expanded(shadow_report):
    q = pl.LazyFrame({"g": [1, 1], "x": [2, 3]}).group_by("g").agg(pl.all().sum())
    assert q.collect_schema() == {"g": pl.Int64, "x": pl.Int64}
    assert q.collect().to_dict(as_series=False) == {"g": [1], "x": [5]}
    assert_not_expanded(shadow_report())
