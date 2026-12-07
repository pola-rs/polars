import io

import polars as pl
import pytest
from dtype_shadow import classify
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def test_missing_top_k_count_is_an_invalid_original_call(shadow_report):
    frame = pl.LazyFrame({"a": [1.0]})
    # The Python builder supplies k; expression deserialization can omit it.
    missing_count = pl.Expr.deserialize(
        io.StringIO(
            '{"Function":{"input":[{"Column":"a"}],"function":{"TopK":{"descending":false}}}}'
        ),
        format="json",
    )
    with pytest.raises(
        pl.exceptions.InvalidOperationError, match="missing argument 'k' in `top_k`"
    ):
        frame.select(missing_count).collect_schema()

    assert frame.select(pl.col("a").top_k(1)).collect()["a"].to_list() == [1.0]
    report = shadow_report()
    (missing,) = report["schema_records"]
    assert missing["source_path"] == "Expr.Function.TopK"
    assert missing["inputs"] == [{"column": "a", "dtype": "Float64"}]
    assert missing["diagnostic_kind"] == "Invalid"
    assert missing["phase"] == "planning" and missing["error"] == "InvalidOperation"
    assert missing["oracle"] is None and missing["planned"] is None
    assert classify(missing)["observer-error"] == 0

    (valid,) = report["records"]
    assert valid["operation"] == "top_k"
    assert valid["oracle"] == "Float64" and valid["actual_matches"] is True
