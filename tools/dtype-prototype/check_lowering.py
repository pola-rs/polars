import json
import os
import subprocess
import sys

import pytest

import polars as pl


def probe(action):
    lf = pl.LazyFrame({"x": pl.Series([1, None], dtype=pl.UInt8)})
    q = lf.select(
        dynamic=pl.concat_list("x", pl.lit(700)),
        typed=pl.concat_list("x", pl.lit(700, pl.Int32)),
        wide=pl.col("x") + (pl.lit(300) + pl.lit(-1)),
        narrow=pl.col("x") + (pl.lit(-300) + pl.lit(301)),
    )
    if action == "schema":
        return str(q.collect_schema())
    if action == "explain":
        return q.explain()
    result = q.collect()
    with pytest.raises(pl.exceptions.PolarsError) as err:
        lf.select(pl.col("x") + pl.lit("bad")).collect()
    return [
        str(result.schema),
        result.to_dict(as_series=False),
        type(err.value).__name__,
        str(err.value),
    ]


@pytest.mark.parametrize("action", ["schema", "collect", "explain"])
def test_select_lowering_trace(action):
    def run(enabled):
        return subprocess.run(
            [sys.executable, __file__, action],
            env={**os.environ, "POLARS_DTYPE_TRACE": str(int(enabled))},
            text=True,
            capture_output=True,
            check=True,
        )

    off, on = run(False), run(True)
    assert on.stdout == off.stdout
    prefix = "POLARS_DTYPE_TRACE "
    assert prefix not in off.stderr
    records = [
        json.loads(line.removeprefix(prefix))
        for line in on.stderr.splitlines()
        if line.startswith(prefix)
    ]
    assert records, "no original calls captured; build with the dtype-trace feature"
    x = {"column": "x", "dtype": "UInt8"}
    for name, rhs in (("typed", {"typed": "Int32"}), ("dynamic", {"int": "700"})):
        calls = [r for r in records if r["output"] == name]
        assert calls
        assert all(
            r["scope"] == "select"
            and r["op"] == "concat_list"
            and r["before"] == r["after"] == [x, rhs]
            for r in calls
        )
    for name, a, b, result in (
        ("wide", "300", "-1", "UInt16"),
        ("narrow", "-300", "301", "UInt8"),
    ):
        calls = [r for r in records if r["output"] == name]
        assert calls
        assert all(
            r["op"] == "add" and r["before"] == [x, {"add": [{"int": a}, {"int": b}]}]
            for r in calls
        )
        if action == "schema":
            assert all(r["after"] == [{"cast": "Int16"}] * 2 for r in calls)
        else:
            assert any(r["after"][1] == {"typed": result} for r in calls)


if __name__ == "__main__":
    print(json.dumps(probe(sys.argv[1])))
