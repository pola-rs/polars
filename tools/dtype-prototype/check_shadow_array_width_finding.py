import os

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


@pytest.mark.shadow_finding_probe
@pytest.mark.parametrize("use_selector", [True, False], ids=["first", "column"])
@pytest.mark.parametrize(
    "rows", [[[1], [2]], [None], []], ids=["rows", "null", "empty"]
)
def test_array_add_unequal_widths(shadow_report, request, use_selector, rows):
    if not request.config.getoption("--dtype-shadow-report-only", default=False):
        pytest.skip(
            "report-only fixture for planning versus runtime Array width checks"
        )

    narrow, wide = pl.Array(pl.Int64, 1), pl.Array(pl.Int64, 2)
    lhs = pl.first() if use_selector else pl.col("a")
    rhs = pl.Series("b", [[1, 1]], dtype=wide)
    query = pl.LazyFrame({"a": rows}, schema={"a": narrow}).select(lhs + rhs)
    assert query.collect_schema() == {"a": narrow}

    affinity = os.environ.get("POLARS_ENGINE_AFFINITY")
    try:
        result = query.collect()
    except pl.exceptions.InvalidOperationError as exc:
        assert "differing dtypes" in str(exc)
        assert rows or affinity != "streaming"
        returned = False
    else:
        assert not rows and affinity != "in-memory"
        assert result.schema == {"a": narrow}
        assert result.is_empty()
        returned = True

    report = shadow_report()
    (schema,) = report["schema_records"]
    (collect,) = report["records"]
    left = {"column": "a", "dtype": {"Array": ["Int64", 1]}}
    if use_selector:
        left["selector"] = {"kind": "ByIndex", "indices": [0], "strict": True}
    for record in (schema, collect):
        assert record["source_path"] == "Expr.BinaryExpr.Plus"
        assert record["inputs"] == [left, {"series": {"Array": ["Int64", 2]}}]
        assert record["output"] == "a"
        assert record["diagnostic_kind"] == "Invalid"
        assert "array add requires equal widths" in record["diagnostic"]
        assert record["oracle"] is None
        assert record["planned"] == {"Array": ["Int64", 1]}
    assert schema["phase"] == "planned"
    assert schema["actual"] is None
    if returned:
        assert collect["phase"] == "returned"
        assert collect["actual"] == {"Array": ["Int64", 1]}
        assert collect["error"] is None
    else:
        assert collect["phase"] == "planned"
        assert collect["actual"] is None
        assert collect["error"] == "InvalidOperation"
