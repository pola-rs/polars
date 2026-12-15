from __future__ import annotations

import os
import subprocess
import sys


def test_timeout_prints_traceback_and_exits() -> None:
    # this test deliberately aborts.
    # This would go to a core dump by default on systemd-based linux,
    # which can take minutes.
    # CPython's own tests that crash on purpose surpress crash reports like this.
    # https://github.com/python/cpython/blob/efba4d9ccd691511357cbc31d9ef95e15db541bd/Lib/test/support/__init__.py#L2121
    script = """\
import sys
if sys.platform != "win32":
    import resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

import time
import polars as pl

def slow(s):
    time.sleep(30)
    return s

def run_stuck_query():
    pl.LazyFrame({"a": [1]}).select(pl.col("a").map_batches(slow)).collect()

run_stuck_query()
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "POLARS_TIMEOUT_MS": "200"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode != 0
    assert "POLARS_TIMEOUT_MS exceeded" in result.stderr
    assert "in run_stuck_query" in result.stderr
