from datetime import date, datetime, time, timedelta
from decimal import Decimal

import pytest
from dtype_shadow import shadow_report as shadow_report
from late_fields import eager_unary_cases

import polars as pl


@pytest.mark.parametrize(
    ("op", "name", "dtype", "params", "planned", "error", "reason"), eager_unary_cases()
)
def test_unary_dtype_rejected_after_planning(
    shadow_report, op, name, dtype, params, planned, error, reason
):
    examples = {
        "Float64": 65.0,
        "String": "65",
        "Boolean": True,
        "Time": time(1),
        "Date": date(2024, 1, 1),
        "Duration": timedelta(seconds=1),
        "Datetime": datetime(2024, 1, 1),
    }
    x = pl.Series(
        name, [examples[dtype if isinstance(dtype, str) else next(iter(dtype))]]
    )
    namespace, method = op.split(".")
    with pytest.raises(
        getattr(pl.exceptions, error + ("Error" if not error.endswith("Error") else ""))
    ):
        if op == "dt.timestamp(μs)":
            x.dt.epoch("us")
        else:
            getattr(getattr(x, namespace), method)()
    (r,) = shadow_report()["records"]
    assert r["operation"] == op and r["parameters"] == params
    assert r["inputs"] == [{"column": name, "dtype": dtype}]
    assert r["phase"] == "planned" and r["actual"] is None
    assert (r["planned"], r["error"], r["diagnostic"]) == (planned, error, reason)


@pytest.mark.parametrize("op", ["all_horizontal", "any_horizontal"])
def test_wide_truth_conversion_rejects_list_after_planning(shadow_report, op):
    df = pl.DataFrame(
        {
            "cola": [Decimal("1.50")],
            "colb": [[1]],
            "colc": ["a"],
            "cold": ["b"],
            "cole": [1],
        }
    )
    with pytest.raises(pl.exceptions.InvalidOperationError):
        df.select(getattr(pl, op)(*df.columns))
    (r,) = shadow_report()["records"]
    assert r["diagnostic_kind"] == "Invalid" and r["operation"] == op
    assert r["planned"] == "Boolean" and r["actual"] is None
