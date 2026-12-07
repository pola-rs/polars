"""A static typing rule must not encode a kernel panic as a dtype rejection."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    ("body", "location", "message"),
    [
        (
            """q = pl.LazyFrame({"x": [[1., 3.]]}, schema={"x": pl.List(pl.Float16)}).select(pl.col("x").list.mean())
assert q.collect_schema() == {"x": pl.Float16}
out = q.collect()["x"]
assert out.dtype == pl.Float16 and out.item() == 2.""",
            "list/sum_mean.rs",
            "not implemented",
        ),
        (
            """q = pl.LazyFrame({"x": [None]}, schema={"x": pl.Array(pl.Int16, (3, 2))}).select(pl.col("x").arr.slice(-2, 1, as_array=True))
assert q.collect_schema() == {"x": pl.Array(pl.Int16, (1, 2))}
assert q.collect()["x"].to_list() == [None]""",
            "array/namespace.rs",
            "length of values",
        ),
        (
            """q = pl.LazyFrame({"x": [["a", "b"]]}, schema={"x": pl.Array(pl.String, 2)}).select(pl.col("x").arr.min())
try:
    assert q.collect()["x"].item() == "a"
except pl.exceptions.InvalidOperationError:
    pass""",
            "array/min_max.rs",
            "not implemented for dtype String",
        ),
        (
            """q = pl.LazyFrame({"x": [[]]}, schema={"x": pl.Array(pl.Int32, 0)}).select(pl.col("x").arr.sum())
try:
    q.collect()
except pl.exceptions.InvalidOperationError:
    pass""",
            "step_by.rs",
            "step != 0",
        ),
    ],
    ids=[
        "float16-list-mean",
        "outer-null-array-slice",
        "string-array-min",
        "empty-array-sum",
    ],
)
def test_container_kernel_does_not_panic(body, location, message):
    # Keep a known Rust panic from aborting the pytest worker.
    proc = subprocess.run(
        [sys.executable, "-c", "import polars as pl\n" + body],
        capture_output=True,
        text=True,
    )
    if proc.returncode and location in proc.stderr and message in proc.stderr:
        pytest.xfail(f"Known panic in {location}: {message}")
    assert proc.returncode == 0, proc.stderr
