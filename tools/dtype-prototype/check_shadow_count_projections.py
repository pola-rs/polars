import polars as pl
import pytest
from check_shadow_null_mask_domains import binary_offset_frame
from check_shadow_preserving_projections import _column_cases, _column_frame
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def _assert_counts(shadow_report, df, metadata, present, total, missing):
    x = pl.col("x")
    out = df.lazy().select(present=x.count(), total=x.len(), missing=x.null_count())
    result = out.collect()
    expected = {"present": [present], "total": [total], "missing": [missing]}
    assert result.schema == dict.fromkeys(expected, pl.UInt32)
    assert result.to_dict(as_series=False) == expected

    report = shadow_report()
    records = [r for r in report["records"] if r["query"] == report["collects"]]
    assert len(records) == len(expected)
    assert {r["output"] for r in records} == expected.keys()
    for r in records:
        name = r["output"]
        assert r["scope"] == "select"
        assert r["inputs"] == [{"column": "x", "dtype": metadata}]
        if name == "missing":
            assert r["source_path"] == "Expr.Function.NullCount"
            assert r["parameters"] == {}
        else:
            assert r["source_path"] == "Expr.Agg.Count"
            assert r["parameters"].keys() == {"include_nulls"}
            assert r["parameters"]["include_nulls"] is (name == "total")
        assert r["diagnostic_kind"] is None
        assert r["oracle"] == r["planned"] == r["actual"] == "UInt32"
        assert (
            r["plan_matches"] is r["actual_matches"] is r["plan_actual_matches"] is True
        )


@pytest.mark.parametrize(("dtype", "values", "metadata"), list(_column_cases()))
def test_direct_count_constructor(shadow_report, dtype, values, metadata):
    total = len(values)
    missing = sum(value is None for value in values)
    _assert_counts(
        shadow_report,
        _column_frame(dtype, values),
        metadata,
        present=total - missing,
        total=total,
        missing=missing,
    )


@pytest.mark.parametrize(
    ("values", "present", "total", "missing"),
    [
        pytest.param([], 0, 0, 0, id="empty"),
        pytest.param([None, None], 0, 2, 2, id="all-null"),
        pytest.param([[], [None]], 2, 2, 0, id="present-parents"),
    ],
)
def test_count_outer_list_validity(shadow_report, values, present, total, missing):
    _assert_counts(
        shadow_report,
        _column_frame(pl.List(pl.Int32), values),
        "List(Int32)",
        present=present,
        total=total,
        missing=missing,
    )


def test_count_binary_offset(shadow_report):
    _assert_counts(
        shadow_report,
        binary_offset_frame(),
        "BinaryOffset",
        present=1,
        total=2,
        missing=1,
    )
