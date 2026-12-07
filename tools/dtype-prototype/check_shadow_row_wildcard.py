import polars as pl
import polars.selectors as cs
import pyarrow as pa
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414
from polars.functions.lazy import _row_encode


def _arrow(series):
    return series.to_arrow(compat_level=pl.CompatLevel.newest())


def _assert_unattributed(records):
    (record,) = records
    assert record["operation"] == "row_encode"
    assert record["diagnostic_kind"] == "Unsupported"
    assert record["oracle"] is record["output"] is None
    assert record["planned"] is record["actual"] is None
    assert record["plan_matches"] is record["actual_matches"] is None
    assert "input_selector" not in record
    assert "expansion_index" not in record


@pytest.mark.parametrize(
    ("columns", "dtypes", "descending", "nulls_last"),
    [
        (
            {"z": [1, None], "a": [3, 5], "m": [-2, 4]},
            ["Int64"] * 3,
            [False] * 3,
            [False] * 3,
        ),
        (
            {"z": [1, None], "a": ["oak", "elm"]},
            ["Int64", "String"],
            [True],
            [False, True],
        ),
        (
            {"a": ["oak", "elm"], "z": [1, None]},
            ["String", "Int64"],
            [True],
            [False, True],
        ),
    ],
)
def test_frame_row_encode_observes_one_ordered_call(
    shadow_report, columns, dtypes, descending, nulls_last
):
    frame = pl.DataFrame(columns)
    names = list(columns)
    wildcard = frame._row_encode(descending=descending, nulls_last=nulls_last)
    explicit = frame.select_seq(
        _row_encode(names, descending=descending, nulls_last=nulls_last)
    ).to_series()
    assert wildcard.name == explicit.name == names[0]
    assert _arrow(wildcard).type == pa.large_binary()
    assert _arrow(wildcard).equals(_arrow(explicit))

    report = shadow_report()
    assert report["collects"] == 2
    assert report["schemas"] == 0
    observed, explicit_record = report["records"]
    assert observed["input_selector"] == {"kind": "Wildcard"}
    assert "input_selector" not in explicit_record
    for r in (observed, explicit_record):
        assert r["operation"] == "row_encode" and r["family"] == "representation"
        assert r["source_path"] == "Expr.Function.RowEncode"
        assert r["root_index"] == 0 and r["root_count"] == 1
        assert r["scope"] == "select" and r["aliases"] == []
        assert r["output"] == names[0]
        assert "expansion_index" not in r and "input_steps" not in r
        assert r["inputs"] == [
            {"column": name, "dtype": dtype}
            for name, dtype in zip(names, dtypes, strict=True)
        ]
        assert r["parameters"] == {
            "variant": {
                "ordered": True,
                "descending": descending,
                "nulls_last": nulls_last,
            },
            "output": "binary_offset",
            "encode_nulls": None,
            "propagate_nulls": False,
        }
        assert r["diagnostic_kind"] is None
        assert r["oracle"] == r["planned"] == r["actual"] == "BinaryOffset"
        assert r["plan_matches"] is r["actual_matches"] is True


@pytest.mark.parametrize(
    "columns",
    [
        {"z": [1], "opaque": pl.Series(["oak"], dtype=pl.Categorical)},
        {f"c{i}": [i] for i in range(33)},
        {"z": [1], "x" * (16 * 1024): [2]},
        {"z": [1], "__PL_ELEMENT": [2]},
        {"z": [1], "__PL_STRUCTFIELDS": [{"field": 2}]},
    ],
    ids=["mixed_metadata", "width", "metadata_budget", "element", "struct_fields"],
)
def test_frame_row_encode_declines_unproven_frame_columns(shadow_report, columns):
    result = pl.DataFrame(columns)._row_encode()
    assert _arrow(result).type == pa.large_binary()
    assert len(result) == 1
    _assert_unattributed(shadow_report()["records"])


@pytest.mark.parametrize(
    "exprs",
    [cs.by_name("x", "y"), cs.integer() - cs.by_name("y"), [pl.all(), pl.lit(1)]],
    ids=["by_name", "selector_algebra", "mixed_operands"],
)
def test_frame_row_encode_declines_other_selector_shapes(shadow_report, exprs):
    result = pl.DataFrame({"x": [1], "y": [-1]}).select_seq(_row_encode(exprs))
    assert result.width == 1
    assert _arrow(result.to_series()).type == pa.large_binary()
    _assert_unattributed(shadow_report()["records"])


@pytest.mark.parametrize(
    ("columns", "kwargs", "error", "match"),
    [
        ({}, {}, pl.exceptions.InvalidOperationError, "at least 1 input"),
        (
            {"z": [1], "a": [2], "m": [3]},
            {"descending": [True, False]},
            pl.exceptions.ComputeError,
            "length of `descending`",
        ),
        (
            {"z": [1], "a": [2]},
            {"encode_nulls": [True]},
            pl.exceptions.ShapeError,
            "encode_nulls options",
        ),
    ],
    ids=["empty_frame", "ordering_arity", "encode_nulls_arity"],
)
def test_frame_row_encode_declines_unproven_layout(
    shadow_report, columns, kwargs, error, match
):
    with pytest.raises(error, match=match):
        pl.DataFrame(columns).lazy().select_seq(
            _row_encode(pl.all(), **kwargs)
        ).collect_schema()
    _assert_unattributed(shadow_report()["schema_records"])


def test_wildcard_does_not_read_callback_declared_schema(shadow_report):
    calls = []

    def passthrough(frame):
        calls.append(frame.height)
        return frame

    result = (
        pl.DataFrame({"x": [1]})
        .lazy()
        .map_batches(passthrough, schema={"x": pl.Int64})
        .select_seq(_row_encode(pl.all()))
        .collect()
    )
    assert calls == [1]
    assert _arrow(result.to_series()).type == pa.large_binary()
    report = shadow_report()
    assert report["collects"] == 1
    assert report["records"] == []
