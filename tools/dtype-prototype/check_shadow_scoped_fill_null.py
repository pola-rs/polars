import polars as pl
import pytest
from check_shadow_eval import assert_typed
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


@pytest.mark.parametrize(
    ("variant", "dtype", "data", "expected"),
    [
        ("ListAgg", pl.List(pl.Int64), [[4, None], [], None], [5, 0, None]),
        ("ListAgg", pl.List(pl.Int64), [], []),
        ("ArrayAgg", pl.Array(pl.Int64, 2), [[4, None], None], [5, None]),
        ("ArrayAgg", pl.Array(pl.Int64, 0), [[]], [0]),
    ],
)
def test_scoped_fill_null_sum(shadow_report, variant, dtype, data, expected):
    # From List/Array test_eval.py: test_{list,arr}_agg_sum.
    col = pl.col("a")
    agg = col.list.agg if variant == "ListAgg" else col.arr.agg
    q = pl.LazyFrame({"a": data}, schema={"a": dtype}).select(
        agg(pl.element().fill_null(1).sum())
    )
    assert q.collect_schema() == {"a": pl.Int64}
    out = q.collect()["a"]
    assert out.dtype == pl.Int64 and out.to_list() == expected

    report = shadow_report()
    for lane in ("schema_records", "records"):
        (r,) = report[lane]
        assert r["source_path"] == f"Expr.Eval.{variant}"
        assert_typed(r, "Int64")
        reduction = r["inputs"][1]
        assert reduction["operation"] == "agg.sum" and reduction["oracle"] == "Int64"
        (fill,) = reduction["inputs"]
        assert fill["operation"] == "fill_null" and fill["oracle"] == "Int64"
        assert fill["inputs"] == [
            {"binding": "element", "dtype": "Int64"},
            {"int": "1"},
        ]


def test_scoped_fill_null_broadcasts_capture_in_either_position(shadow_report):
    dtype = pl.Array(pl.Int64, 2)
    frame = pl.LazyFrame(
        {"a": [[None, 4], [8, None], [None, None], None], "x": [3, None, 7, 9]},
        schema={"a": dtype, "x": pl.Int64},
    )
    a, e, x = pl.col("a").arr, pl.element(), pl.col("x")
    q = frame.select(
        filled=a.eval(e.fill_null(x)),
        reversed_roles=a.eval(x.fill_null(e)),
        rows=a.eval(e.fill_null(e.reverse())),
    )
    schema = {"filled": dtype, "reversed_roles": dtype, "rows": dtype}
    assert q.collect_schema() == schema
    out = q.collect()
    assert out.schema == schema
    assert out.rows() == [
        ([3, 4], [3, 3], [4, 4]),
        ([8, None], [8, None], [8, 8]),
        ([7, 7], [7, 7], [None, None]),
        (None, None, None),
    ]

    report = shadow_report()
    element = {"binding": "element", "dtype": "Int64"}
    capture = {"binding": "row_column", "column": "x", "dtype": "Int64"}
    for lane in ("schema_records", "records"):
        assert [r["output"] for r in report[lane]] == list(schema)
        filled, reversed_roles, rows = report[lane]
        for r in (filled, reversed_roles, rows):
            assert r["source_path"] == "Expr.Eval.Array"
            assert r["parameters"] == {"as_list": False}
            assert_typed(r, {"Array": ["Int64", 2]})
            assert r["inputs"][1]["operation"] == "fill_null"
        assert filled["inputs"][1]["inputs"] == [element, capture]
        assert reversed_roles["inputs"][1]["inputs"] == [capture, element]
        receiver, peer = rows["inputs"][1]["inputs"]
        assert receiver == element
        assert peer["operation"] == "reverse" and peer["inputs"] == [element]


def test_scoped_fill_null_does_not_prove_width_or_variable_alignment(shadow_report):
    frame = pl.LazyFrame(
        {"a": [[None, 4, 4]], "x": [7]},
        schema={"a": pl.Array(pl.Int64, 3), "x": pl.Int64},
    )
    a, e = pl.col("a").arr, pl.element()
    variable = e.unique(maintain_order=True)
    filled = variable.fill_null(pl.col("x"))
    with pytest.raises(pl.exceptions.InvalidOperationError, match="as_list"):
        frame.select(a.eval(filled)).collect_schema()

    q = frame.select(a.agg(filled))
    out = q.collect()["a"]
    assert out.dtype == pl.List(pl.Int64) and out.to_list() == [[7, 4]]

    unaligned = frame.select(a.agg(variable.fill_null(e)))
    assert unaligned.collect_schema() == {"a": pl.List(pl.Int64)}
    report = shadow_report()
    rejected, unknown = report["schema_records"]
    assert rejected["source_path"] == "Expr.Eval.Array"
    assert rejected["diagnostic_kind"] == "Invalid" and rejected["oracle"] is None
    assert unknown["source_path"] == "Expr.Eval.ArrayAgg"
    assert unknown["diagnostic_kind"] == "Unsupported" and unknown["oracle"] is None
    (r,) = report["records"]
    assert r["source_path"] == "Expr.Eval.ArrayAgg"
    assert_typed(r, "List(Int64)")
    fill = r["inputs"][1]
    assert fill["operation"] == "fill_null"
    assert fill["inputs"][0]["operation"] == "unique"
    assert fill["inputs"][1] == {
        "binding": "row_column",
        "column": "x",
        "dtype": "Int64",
    }
