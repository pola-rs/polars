import operator

import pytest
from dtype_shadow import shadow_report as shadow_report

import polars as pl


@pytest.mark.parametrize(
    ("op", "dtype"),
    [
        (operator.eq, pl.Boolean),
        (operator.ne, pl.Boolean),
        (pl.Expr.eq_missing, pl.Boolean),
        (pl.Expr.ne_missing, pl.Boolean),
        (operator.lt, pl.Boolean),
        (operator.le, pl.Boolean),
        (operator.gt, pl.Boolean),
        (operator.ge, pl.Boolean),
        (operator.add, pl.Int16),
        (operator.sub, pl.Int16),
        (operator.mul, pl.Int16),
        (operator.floordiv, pl.Int16),
        (operator.mod, pl.Int16),
        (operator.and_, pl.Int16),
        (operator.or_, pl.Int16),
        (operator.xor, pl.Int16),
        (operator.truediv, pl.Float64),
    ],
)
def test_typed_integer_operator(shadow_report, op, dtype):
    frame = pl.LazyFrame({"a": [5], "b": [2]}, schema={"a": pl.Int16, "b": pl.Int16})
    result = frame.select(out=op(pl.col("a"), pl.col("b"))).collect()
    assert result.schema == {"out": dtype}
    (record,) = shadow_report()["records"]
    assert record["oracle"] == str(dtype)
    assert record["actual_matches"] is True and record["plan_matches"] is True
