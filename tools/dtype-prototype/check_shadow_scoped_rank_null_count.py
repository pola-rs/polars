import polars as pl
import pytest
from check_shadow_eval import assert_typed
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


@pytest.mark.parametrize(
    ("variant", "width", "data", "expected"),
    [
        (
            "ListAgg",
            None,
            [[3, None, 1, 3], [], None],
            [([2.5, None, 1.0, 2.5], 1, 1), ([], 0, 0), (None, None, None)],
        ),
        ("ListAgg", None, [], []),
        (
            "ArrayAgg",
            4,
            [[3, None, 1, 3], None],
            [([2.5, None, 1.0, 2.5], 1, 1), (None, None, None)],
        ),
        ("ArrayAgg", 4, [], []),
        ("ArrayAgg", 0, [[]], [([], 0, 0)]),
    ],
)
def test_rank_and_null_count_in_agg(shadow_report, variant, width, data, expected):
    # From List/Array test_eval.py: test_{list,arr}_agg_parametric.
    elem = pl.element()
    idx = pl.get_index_type()
    idx_label = str(idx)
    col = pl.col("a")
    if width is None:
        payload = pl.List(pl.Int64)
        payload_label = "List(Int64)"
        agg, operation = col.list.agg, "list.agg"
    else:
        payload = pl.Array(pl.Int64, width)
        payload_label = {"Array": ["Int64", width]}
        agg, operation = col.arr.agg, "array.agg"
    q = pl.LazyFrame({"a": data}, schema={"a": payload}).select(
        ranks=agg(elem.rank()),
        nulls=agg(elem.null_count()),
        rank_nulls=agg(elem.rank().null_count()),
    )
    schema = {"ranks": pl.List(pl.Float64), "nulls": idx, "rank_nulls": idx}
    assert q.collect_schema() == schema
    out = q.collect()
    assert out.schema == schema and out.rows() == expected

    report = shadow_report()
    element = {"binding": "element", "dtype": "Int64"}
    for lane in ("schema_records", "records"):
        ranks, nulls, rank_nulls = report[lane]
        assert [r["output"] for r in report[lane]] == list(schema)
        for r in report[lane]:
            assert r["source_path"] == f"Expr.Eval.{variant}"
            assert r["scope"] == "select" and r["operation"] == operation
            assert r["inputs"][0] == {"column": "a", "dtype": payload_label}
        assert_typed(ranks, "List(Float64)")
        assert_typed(nulls, idx_label)
        assert_typed(rank_nulls, idx_label)
        rank = ranks["inputs"][1]
        assert rank["operation"] == "rank" and rank["oracle"] == "Float64"
        assert rank["parameters"]["method"] == "average"
        assert rank["inputs"] == [element]
        for r, receiver in ((nulls, element), (rank_nulls, rank)):
            body = r["inputs"][1]
            assert body["operation"] == "null_count" and body["oracle"] == idx_label
            assert body["inputs"] == [receiver]


def test_rank_keeps_fixed_array_width(shadow_report):
    # From Array test_eval.py: test_eval_basic.
    q = pl.LazyFrame({"a": [[8, 5], None]}, schema={"a": pl.Array(pl.Int64, 2)}).select(
        pl.col("a").arr.eval(pl.element().rank())
    )
    schema = {"a": pl.Array(pl.Float64, 2)}
    assert q.collect_schema() == schema
    out = q.collect()
    assert out.schema == schema and out["a"].to_list() == [[2.0, 1.0], None]
    report = shadow_report()
    for lane in ("schema_records", "records"):
        (r,) = report[lane]
        assert r["source_path"] == "Expr.Eval.Array"
        assert r["parameters"] == {"as_list": False}
        assert_typed(r, {"Array": ["Float64", 2]})
        rank = r["inputs"][1]
        assert rank["operation"] == "rank"
        assert rank["inputs"] == [{"binding": "element", "dtype": "Int64"}]


def test_rank_keeps_scalar_capture_shape(shadow_report):
    q = pl.LazyFrame({"a": [[4, 2], []], "x": [8, 9]}).select(
        pl.col("a").list.agg(pl.col("x").rank())
    )
    out = q.collect()
    assert out.schema == {"a": pl.Float64} and out["a"].to_list() == [1.0, 1.0]
    (r,) = shadow_report()["records"]
    assert r["source_path"] == "Expr.Eval.ListAgg"
    assert_typed(r, "Float64")
    rank = r["inputs"][1]
    assert rank["operation"] == "rank"
    assert rank["inputs"] == [
        {"binding": "row_column", "column": "x", "dtype": "Int64"}
    ]


@pytest.mark.parametrize(
    ("body", "op"),
    [
        (pl.col("x").rank(), "rank"),
        (pl.element().drop_nulls().rank(), "rank"),
        (pl.element().null_count(), "null_count"),
    ],
)
def test_fixed_array_rejects_non_row_shape(shadow_report, body, op):
    # All values survive drop_nulls in this frame, but this proves no width.
    frame = pl.LazyFrame(
        {"a": [[4, 2]], "x": [8]}, schema_overrides={"a": pl.Array(pl.Int64, 2)}
    )
    with pytest.raises(pl.exceptions.InvalidOperationError, match="as_list"):
        frame.select(pl.col("a").arr.eval(body)).collect_schema()
    (r,) = shadow_report()["schema_records"]
    assert r["source_path"] == "Expr.Eval.Array"
    assert r["inputs"][1]["operation"] == op
    assert r["diagnostic_kind"] == "Invalid"
    assert r["oracle"] is r["planned"] is None


def test_null_count_requires_independent_operand_shape(shadow_report):
    def must_not_run(_):
        pytest.fail("dtype checking must not run a callback")

    e = pl.element()
    body = e.map_batches(must_not_run, return_dtype=pl.Int64).null_count()
    q = pl.LazyFrame({"a": [[1]]}).select(pl.col("a").list.agg(body))
    assert q.collect_schema() == {"a": pl.get_index_type()}
    (r,) = shadow_report()["schema_records"]
    assert r["source_path"] == "Expr.Eval.ListAgg"
    assert r["diagnostic_kind"] == "Unsupported" and r["oracle"] is None
