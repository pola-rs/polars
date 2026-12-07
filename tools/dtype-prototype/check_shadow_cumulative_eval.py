import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([], []),
        ([3, None, 7, None], [(3, None), (3, None), (3, 7), (3, None)]),
    ],
)
def test_cumulative_eval_uses_bound_scalar_body_dtype(shadow_report, values, expected):
    q = pl.LazyFrame({"n": values}, schema={"n": pl.Int16}).select(
        pl.col("n").cumulative_eval(pl.element().first(), min_samples=0),
        last=pl.col("n").cumulative_eval(
            pl.element().cast(pl.Int32).last(), min_samples=2
        ),
    )
    schema = {"n": pl.Int16, "last": pl.Int32}
    assert q.collect_schema() == schema
    result = q.collect()
    assert result.schema == schema
    assert result.rows() == expected

    report = shadow_report()
    for key in ("schema_records", "records"):
        first, last = report[key]
        assert first["output"] == "n" and last["output"] == "last"
        for r, dtype, min_samples in ((first, "Int16", 0), (last, "Int32", 2)):
            assert r["operation"] == "cumulative_eval"
            assert r["source_path"] == "Expr.Eval.Cumulative"
            assert r["parameters"] == {"min_samples": min_samples}
            assert r["inputs"][0] == {"column": "n", "dtype": "Int16"}
            assert r["oracle"] == r["planned"] == dtype
            assert r["plan_matches"] is True
            if key == "records":
                assert r["actual"] == dtype and r["actual_matches"] is True
        element = {"binding": "element", "dtype": "Int16"}
        first_body = first["inputs"][1]
        last_body = last["inputs"][1]
        assert first_body["operation"] == "agg.first" and first_body["inputs"] == [
            element
        ]
        assert last_body["operation"] == "agg.last"
        cast = last_body["inputs"][0]
        assert cast["operation"] == "cast" and cast["inputs"] == [element]
        assert cast["oracle"] == "Int32"


def test_cumulative_eval_rejects_a_proven_row_body(shadow_report):
    q = pl.LazyFrame({"n": [2, 4]}, schema={"n": pl.Int16}).select(
        pl.col("n").cumulative_eval(pl.element())
    )
    with pytest.raises(pl.exceptions.InvalidOperationError, match="non-scalar"):
        q.collect_schema()
    (r,) = shadow_report()["schema_records"]
    assert r["source_path"] == "Expr.Eval.Cumulative"
    assert r["inputs"][1] == {"binding": "element", "dtype": "Int16"}
    assert r["diagnostic_kind"] == "Invalid"
    assert r["oracle"] is None and r["planned"] is None


def test_cumulative_eval_does_not_infer_captured_or_derived_contexts(shadow_report):
    frame = pl.LazyFrame(
        {"n": [2, 4], "other": [10, 20]}, schema={"n": pl.Int16, "other": pl.Int16}
    )
    q = frame.select(
        capture=pl.col("n").cumulative_eval(pl.element().last() + pl.col("other")),
        derived=pl.col("n").cast(pl.Int32).cumulative_eval(pl.element().last()),
    )
    assert q.collect_schema() == {"capture": pl.Int16, "derived": pl.Int32}
    assert q.collect().rows() == [(12, 2), (24, 4)]
    report = shadow_report()
    for key in ("schema_records", "records"):
        capture, derived = report[key]
        for r in (capture, derived):
            assert r["source_path"] == "Expr.Eval.Cumulative"
            assert r["diagnostic_kind"] == "Unsupported"
            assert r["oracle"] is None and r["planned"] is None and r["actual"] is None
        assert capture["inputs"][1] == {
            "unavailable": "outer column capture in a scoped body"
        }
        assert derived["inputs"][0]["operation"] == "cast"
        assert derived["inputs"][1] == {"unavailable": "evaluation body was not bound"}
