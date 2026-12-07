import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414
from polars.testing import assert_series_equal


def _assert_eval(record, variant, dtype):
    assert record["source_path"] == f"Expr.Eval.{variant}"
    assert record["diagnostic_kind"] is None
    assert record["oracle"] == record["planned"] == dtype
    assert record["plan_matches"] is True
    if record["phase"] == "returned":
        assert record["actual"] == dtype
        assert record["actual_matches"] is True
        assert record["plan_actual_matches"] is True


def _assert_body(record, operation, parameters):
    body = record["inputs"][1]
    assert body["operation"] == f"agg.{operation}"
    assert body["parameters"] == parameters
    assert body["inputs"] == [{"binding": "element", "dtype": "Int8"}]


@pytest.mark.parametrize(
    ("method", "args", "operation", "parameters", "result_dtype", "expected"),
    [
        ("min", {}, "min", {"propagate_nans": False}, "Int8", (2, None)),
        ("max", {}, "max", {"propagate_nans": False}, "Int8", (6, None)),
        ("median", {}, "median", {}, "Float64", (4.0, None)),
        ("n_unique", {}, "n_unique", {}, "index", (4, 0)),
        ("first", {}, "first", {}, "Int8", (None, None)),
        ("first", {"ignore_nulls": True}, "first_non_null", {}, "Int8", (4, None)),
        ("last", {}, "last", {}, "Int8", (None, None)),
        ("last", {"ignore_nulls": True}, "last_non_null", {}, "Int8", (6, None)),
        ("mean", {}, "mean", {}, "Float64", (4.0, None)),
        (
            "implode",
            {},
            "implode",
            {"maintain_order": True},
            "list",
            ([None, 4, 2, 6, None], []),
        ),
        ("count", {}, "count", {"include_nulls": False}, "index", (3, 0)),
        ("len", {}, "count", {"include_nulls": True}, "index", (5, 0)),
        ("sum", {}, "sum", {}, "Int64", (12, 0)),
        ("std", {"ddof": 1}, "std", {"ddof": 1}, "Float64", (2.0, None)),
        ("var", {"ddof": 1}, "var", {"ddof": 1}, "Float64", (4.0, None)),
    ],
)
def test_scoped_reduction_is_one_value_not_one_flattened_element(
    shadow_report, method, args, operation, parameters, result_dtype, expected
):
    frame = pl.LazyFrame(
        {"x": [[None, 4, 2, 6, None], [], None]}, schema={"x": pl.List(pl.Int8)}
    )
    index = pl.get_index_type()
    index_label = "UInt32" if index == pl.UInt32 else "UInt64"
    dtype, described = {
        "index": (index, index_label),
        "Int8": (pl.Int8, "Int8"),
        "Int64": (pl.Int64, "Int64"),
        "Float64": (pl.Float64, "Float64"),
        "list": (pl.List(pl.Int8), "List(Int8)"),
    }[result_dtype]
    listed_dtype = (
        {"List": described} if result_dtype == "list" else f"List({described})"
    )
    body = getattr(pl.element(), method)(**args)
    xs = pl.col("x").list
    q = frame.select(scalar=xs.agg(body), listed=xs.eval(body))
    assert q.collect_schema() == {"scalar": dtype, "listed": pl.List(dtype)}
    out = q.collect()
    populated, empty = expected
    assert_series_equal(
        out["scalar"], pl.Series("scalar", [populated, empty, None], dtype)
    )
    assert_series_equal(
        out["listed"], pl.Series("listed", [[populated], [empty], None], pl.List(dtype))
    )
    report = shadow_report()
    for key in ("schema_records", "records"):
        scalar, listed = report[key]
        _assert_eval(scalar, "ListAgg", described)
        _assert_eval(listed, "List", listed_dtype)
        for r in (scalar, listed):
            _assert_body(r, operation, parameters)
            assert r["inputs"][1]["oracle"] == described


def test_item_can_return_null_for_an_empty_list_without_changing_shape(shadow_report):
    frame = pl.LazyFrame({"x": [[7], [], [None], None]}, schema={"x": pl.List(pl.Int8)})
    xs = pl.col("x").list
    body = pl.element().item(allow_empty=True)
    q = frame.select(scalar=xs.agg(body), listed=xs.eval(body))
    assert q.collect_schema() == {"scalar": pl.Int8, "listed": pl.List(pl.Int8)}
    assert q.collect().rows() == [
        (7, [7]),
        (None, [None]),
        (None, [None]),
        (None, None),
    ]
    for key in ("schema_records", "records"):
        scalar, listed = shadow_report()[key]
        _assert_eval(scalar, "ListAgg", "Int8")
        _assert_eval(listed, "List", "List(Int8)")
        for r in (scalar, listed):
            _assert_body(r, "item", {"allow_empty": True})


@pytest.mark.parametrize(
    ("values", "allow_empty", "message"),
    [
        ([], False, "got none"),
        ([1, 2], False, "got 2 values"),
        ([1, 2], True, "got 2 values"),
    ],
)
def test_item_cardinality_failure_is_not_a_dtype_rejection(
    shadow_report, values, allow_empty, message
):
    q = pl.LazyFrame({"x": [values]}, schema={"x": pl.List(pl.Int8)}).select(
        pl.col("x").list.agg(pl.element().item(allow_empty=allow_empty))
    )
    assert q.collect_schema() == {"x": pl.Int8}
    with pytest.raises(pl.exceptions.ComputeError, match=message):
        q.collect()
    report = shadow_report()
    for key in ("schema_records", "records"):
        (r,) = report[key]
        _assert_eval(r, "ListAgg", "Int8")
        _assert_body(r, "item", {"allow_empty": allow_empty})
        assert r["phase"] == "planned"
        assert r["actual"] is None and r["actual_matches"] is None
    assert report["records"][0]["error"] == "ComputeError"


def test_array_aggregation_returns_one_list_value(shadow_report):
    frame = pl.LazyFrame(
        {"x": [[2, None], None, [3, 4]]}, schema={"x": pl.Array(pl.Int8, 2)}
    )
    xs = pl.col("x").arr
    body = pl.element().implode()
    q = frame.select(scalar=xs.agg(body), listed=xs.eval(body, as_list=True))
    assert q.collect_schema() == {
        "scalar": pl.List(pl.Int8),
        "listed": pl.List(pl.List(pl.Int8)),
    }
    assert q.collect().rows() == [
        ([2, None], [[2, None]]),
        (None, None),
        ([3, 4], [[3, 4]]),
    ]
    for key in ("schema_records", "records"):
        scalar, listed = shadow_report()[key]
        _assert_eval(scalar, "ArrayAgg", "List(Int8)")
        _assert_eval(listed, "Array", {"List": "List(Int8)"})
        for r in (scalar, listed):
            _assert_body(r, "implode", {"maintain_order": True})


def test_cumulative_eval_keeps_one_aggregate_result_per_prefix(shadow_report):
    frame = pl.LazyFrame({"x": [2, None, 3]}, schema={"x": pl.Int8})
    xs = pl.col("x")
    e = pl.element()
    q = frame.select(
        total=xs.cumulative_eval(e.sum(), min_samples=2),
        prefix=xs.cumulative_eval(e.implode(), min_samples=2),
    )
    assert q.collect_schema() == {"total": pl.Int64, "prefix": pl.List(pl.Int8)}
    assert q.collect().rows() == [(None, None), (None, None), (5, [2, None, 3])]
    for key in ("schema_records", "records"):
        total, prefix = shadow_report()[key]
        _assert_eval(total, "Cumulative", "Int64")
        _assert_body(total, "sum", {})
        _assert_eval(prefix, "Cumulative", "List(Int8)")
        _assert_body(prefix, "implode", {"maintain_order": True})


def test_scoped_aggregate_does_not_bind_an_unproved_child(shadow_report):
    q = pl.LazyFrame({"x": [[1, 1, 2], [3, 4]]}).select(
        pl.col("x").list.agg(pl.element().mode().sum())
    )
    assert q.collect_schema() == {"x": pl.Int64}
    assert q.collect()["x"].to_list() == [1, 7]
    for key in ("schema_records", "records"):
        (r,) = shadow_report()[key]
        assert r["source_path"] == "Expr.Eval.ListAgg"
        assert r["diagnostic_kind"] == "Unsupported"
        assert r["oracle"] is None
        assert r["inputs"][1] == {
            "unavailable": "scoped body shape is not independently known"
        }
