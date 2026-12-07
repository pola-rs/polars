import re
from math import isnan

import polars as pl
import pytest
from check_shadow_null_mask_closure import INTEGER_WIDTH_CASES, METADATA_BOUNDARY_CASES
from check_shadow_null_mask_domains import CONCRETE_COLUMN_CASES, binary_offset_frame
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def _column_frame(dtype, values):
    try:
        return pl.DataFrame({"x": values}, schema={"x": dtype})
    except (pl.exceptions.PanicException, pl.exceptions.ComputeError) as error:
        if re.fullmatch(
            r"activate '(?:dtype-[a-z0-9]+|timezones)' feature", str(error)
        ):
            pytest.skip(str(error))
        if (
            str(error)
            == "cannot make use of the `time_zone` argument without the 'timezones' feature enabled."
        ):
            pytest.skip(str(error))
        raise


def _assert_projection(shadow_report, df, metadata, values, dtype):
    x = pl.col("x")
    overlength = len(values) + 1
    offsets = {"right": 1, "left": -1, "all_null": overlength}
    out = df.lazy().select(
        reversed=x.reverse(), **{name: x.shift(n) for name, n in offsets.items()}
    )
    out = out.collect()
    report = shadow_report()
    records = {
        r["output"]: r for r in report["records"] if r["query"] == report["collects"]
    }
    assert records.keys() == {"reversed", *offsets}
    for name, r in records.items():
        operand = {"column": "x", "dtype": metadata}
        assert r["family"] == "transforms"
        if name == "reversed":
            assert r["source_path"] == "Expr.Function.Reverse"
            assert r["inputs"] == [operand]
        else:
            assert r["source_path"] == "Expr.Function.Shift"
            assert r["inputs"] == [operand, {"int": str(offsets[name])}]
        assert r["parameters"] == {}
        assert r["diagnostic_kind"] is None
        assert r["oracle"] == r["planned"] == r["actual"] == metadata
        assert r["plan_matches"] is r["actual_matches"] is True

    if dtype is not None:
        assert out.schema == dict.fromkeys(records, dtype)
    expected = {
        "reversed": values[::-1],
        "right": [None, *values][: len(values)],
        "left": [*values[1:], None][: len(values)],
        "all_null": [None] * len(values),
    }
    for name, wanted in expected.items():
        column = out[name]
        if dtype is None:
            column = column.cast(pl.Binary)
        actual = column.to_list()
        for item, ref in zip(actual, wanted, strict=True):
            if isinstance(ref, float) and isnan(ref):
                assert isinstance(item, float) and isnan(item)
            else:
                assert item == ref


def _column_cases():
    yield from CONCRETE_COLUMN_CASES
    for dtype, value, metadata in INTEGER_WIDTH_CASES:
        yield pytest.param(dtype, [value, None], metadata, id=f"extreme-{metadata}")
    for case in METADATA_BOUNDARY_CASES:
        dtype, value, metadata = case.values
        yield pytest.param(dtype, [value, None], metadata, id=case.id, marks=case.marks)


@pytest.mark.parametrize(("dtype", "values", "metadata"), list(_column_cases()))
def test_direct_projection_preserves_constructor(
    shadow_report, dtype, values, metadata
):
    _assert_projection(
        shadow_report, _column_frame(dtype, values), metadata, values, dtype
    )


def test_empty_nested_projection_preserves_metadata(shadow_report):
    dtype = pl.List(pl.Int32)
    _assert_projection(
        shadow_report, _column_frame(dtype, []), "List(Int32)", [], dtype
    )


def test_binary_offset_projection_preserves_native_dtype(shadow_report):
    df = binary_offset_frame()
    # BinaryOffset has no Python dtype or to_list conversion.
    values = df["x"].cast(pl.Binary).to_list()
    _assert_projection(shadow_report, df, "BinaryOffset", values, None)
