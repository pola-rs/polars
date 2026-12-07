import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414

IDX_NAME = "UInt32" if pl.get_index_type() == pl.UInt32 else "UInt64"


def assert_selection(
    query,
    shadow_report,
    operation,
    variant,
    dtype,
    descriptor,
    values,
    *,
    name="out",
    parameters=None,
):
    assert query.collect_schema() == {name: dtype}
    assert query.collect()[name].to_list() == values
    report = shadow_report()
    (schema,) = report["schema_records"]
    (execution,) = report["records"]
    for r in (schema, execution):
        assert r["operation"] == operation
        assert r["family"] == "selection"
        assert r["source_path"] == f"Expr.{variant}"
        assert r["parameters"] == (parameters or {})
        assert r["output"] == name
        assert r["oracle"] == r["planned"] == descriptor
        assert r["diagnostic_kind"] is None
        assert r["plan_matches"] is True
    assert execution["actual"] == descriptor
    assert execution["actual_matches"] is True
    return execution


def test_sort_preserves_nested_array_dtype(shadow_report):
    dtype = pl.Array(pl.Int16, 2)
    q = pl.LazyFrame({"x": [None, [1, 2], [2, 1]]}, schema={"x": dtype}).select(
        out=pl.col("x").sort(descending=True, nulls_last=True)
    )
    assert_selection(
        q,
        shadow_report,
        "sort",
        "Sort",
        dtype,
        {"Array": ["Int16", 2]},
        [[2, 1], [1, 2], None],
        parameters={
            "descending": True,
            "nulls_last": True,
            "multithreaded": True,
            "maintain_order": False,
            "limit": None,
        },
    )


def test_sort_by_preserves_payload_and_original_key_order(shadow_report):
    dtype = pl.List(pl.Binary)
    q = pl.LazyFrame(
        {"x": [[b"a"], [b"b"], [b"c"]], "a": [1, 1, 0], "b": [0, 1, 0]},
        schema={"x": dtype, "a": pl.Int16, "b": pl.Int64},
    ).select(out=pl.col("x").sort_by(["a", "b"], descending=[False, True]))
    r = assert_selection(
        q,
        shadow_report,
        "sort_by",
        "SortBy",
        dtype,
        {"List": "Binary"},
        [[b"c"], [b"b"], [b"a"]],
        parameters={
            "descending": [False, True],
            "nulls_last": [False, False],
            "multithreaded": True,
            "maintain_order": False,
            "limit": None,
        },
    )
    assert [arg["column"] for arg in r["inputs"]] == ["x", "a", "b"]


def test_gather_preserves_width_even_on_oob_null(shadow_report):
    dtype = pl.Array(pl.Int16, 2)
    q = pl.LazyFrame(
        {"x": [[1, 2], [3, 4], [5, 6]], "idx": [1, 0, 9]},
        schema={"x": dtype, "idx": pl.Int16},
    ).select(out=pl.col("x").gather("idx", null_on_oob=True))
    assert_selection(
        q,
        shadow_report,
        "gather",
        "Gather",
        dtype,
        {"Array": ["Int16", 2]},
        [[3, 4], [1, 2], None],
        parameters={"returns_scalar": False, "null_on_oob": True},
    )


def test_get_records_original_scalar_flag(shadow_report):
    q = pl.LazyFrame({"x": ["a", "b"]}).select(out=pl.col("x").get(1))
    r = assert_selection(
        q,
        shadow_report,
        "gather",
        "Gather",
        pl.String,
        "String",
        ["b"],
        parameters={"returns_scalar": True, "null_on_oob": False},
    )
    assert r["inputs"][1] == {"int": "1"}


def test_filter_consumes_independently_typed_predicate(shadow_report):
    dtype = pl.Enum(["blue", "red"])
    q = pl.LazyFrame(
        {"x": ["blue", "red", "red"], "y": [1, None, 2]},
        schema={"x": dtype, "y": pl.Int32},
    ).select(out=pl.col("x").filter(pl.col("y").is_not_null()))
    r = assert_selection(
        q,
        shadow_report,
        "filter",
        "Filter",
        dtype,
        {"Enum": ["blue", "red"]},
        ["blue", "red"],
    )
    predicate = r["inputs"][1]
    assert predicate["operation"] == "is_not_null"
    assert predicate["oracle"] == "Boolean"


def test_slice_preserves_payload_with_negative_offset_and_unbounded_length(
    shadow_report,
):
    q = pl.LazyFrame({"x": [10, 20, 30]}, schema={"x": pl.Int16}).select(
        out=pl.col("x").slice(-2)
    )
    r = assert_selection(
        q, shadow_report, "slice", "Slice", pl.Int16, "Int16", [20, 30]
    )
    assert r["inputs"][1] == {"int": "-2"}


@pytest.mark.parametrize(
    "outer", [pl.List(pl.Array(pl.Int16, 2)), pl.Array(pl.Int16, (2, 2))]
)
def test_explode_removes_only_outer_container(shadow_report, outer):
    q = pl.LazyFrame({"x": [[[1, 2], [3, 4]], None]}, schema={"x": outer}).select(
        out=pl.col("x").explode(keep_nulls=False)
    )
    assert_selection(
        q,
        shadow_report,
        "explode",
        "Explode",
        pl.Array(pl.Int16, 2),
        {"Array": ["Int16", 2]},
        [[1, 2], [3, 4]],
        parameters={"empty_as_null": False, "keep_nulls": False},
    )


def test_explode_scalar_is_dtype_identity(shadow_report):
    q = pl.LazyFrame({"x": [b"a", None]}).select(out=pl.col("x").explode())
    assert_selection(
        q,
        shadow_report,
        "explode",
        "Explode",
        pl.Binary,
        "Binary",
        [b"a", None],
        parameters={"empty_as_null": False, "keep_nulls": True},
    )


def test_len_default_name_and_dtype(shadow_report):
    q = pl.LazyFrame({"x": [1, None]}).select(pl.len())
    r = assert_selection(
        q, shadow_report, "len", "Len", pl.get_index_type(), IDX_NAME, [2], name="len"
    )
    assert r["inputs"] == []


def test_grouped_len_only_rowwise_sibling_is_not_compared(shadow_report):
    q = (
        pl.LazyFrame({"g": [1, 1], "x": [2, 1]})
        .group_by("g")
        .agg(pl.len(), sorted=pl.col("x").sort())
    )
    assert q.collect_schema() == {
        "g": pl.Int64,
        "len": pl.get_index_type(),
        "sorted": pl.List(pl.Int64),
    }
    assert q.collect().to_dict(as_series=False) == {
        "g": [1],
        "len": [2],
        "sorted": [[1, 2]],
    }
    report = shadow_report()
    for records in (report["schema_records"], report["records"]):
        (r,) = records
        assert r["output"] == r["operation"] == "len"
        assert r["source_path"] == "Expr.Len"
        assert r["scope"] == "group_by"
        assert r["oracle"] == r["planned"] == IDX_NAME
        assert r["plan_matches"] is True
    assert report["records"][0]["actual_matches"] is True


@pytest.mark.parametrize(
    ("expr", "operation", "variant"),
    [
        (pl.col("x").gather("f"), "gather", "Gather"),
        (pl.col("x").filter(pl.col("f")), "filter", "Filter"),
        (pl.col("x").slice(pl.col("f"), 1), "slice", "Slice"),
        (pl.col("x").slice(0, pl.col("f")), "slice", "Slice"),
    ],
)
def test_invalid_operand_is_not_a_shape_failure(
    shadow_report, expr, operation, variant
):
    q = pl.LazyFrame({"x": [1, 2], "f": [1.0, 0.0]}).select(out=expr)
    with pytest.raises(pl.exceptions.PolarsError):
        q.collect()
    (r,) = shadow_report()["records"]
    assert r["operation"] == operation
    assert r["source_path"] == f"Expr.{variant}"
    assert r["diagnostic_kind"] == "Invalid"
    assert r["oracle"] is r["actual"] is None
    assert r["error"] is not None


@pytest.mark.parametrize(
    ("expr", "operation", "variant"),
    [
        (pl.col("x").get(9), "gather", "Gather"),
        (pl.col("x").slice(pl.col("n"), 1), "slice", "Slice"),
    ],
)
def test_value_or_shape_failure_keeps_independent_dtype(
    shadow_report, expr, operation, variant
):
    q = pl.LazyFrame({"x": [1, 2], "n": [0, 1]}).select(out=expr)
    with pytest.raises(pl.exceptions.PolarsError):
        q.collect()
    (r,) = shadow_report()["records"]
    assert r["operation"] == operation
    assert r["source_path"] == f"Expr.{variant}"
    assert r["oracle"] == "Int64"
    assert r["diagnostic_kind"] is None
    assert r["actual"] is None
    assert r["error"] is not None


def test_sort_by_does_not_backfill_an_opaque_key(shadow_report):
    lf = pl.LazyFrame({"x": ["a", "b"], "k": [2, 1]})
    key = pl.col("k").map_batches(lambda s: s, return_dtype=pl.Int64)
    q = lf.select(out=pl.col("x").sort_by(key))
    assert q.collect_schema() == {"out": pl.String}
    assert q.collect()["out"].to_list() == ["b", "a"]
    (r,) = shadow_report()["records"]
    assert r["operation"] == "sort_by"
    assert r["source_path"] == "Expr.SortBy"
    assert r["diagnostic_kind"] == "Unsupported"
    assert r["oracle"] is None
