"""Checks for the developer harness, independent of a running Spark server."""

import json
import tarfile
from argparse import Namespace

import polars as pl
import pytest

from . import CACHE_VERSION, SPARK_REVISION, SPARK_VERSION
from .replay import compare_frames, replay


def test_comparison():
    expected = pl.DataFrame({"n": [2, 1, None, 1]})
    assert compare_frames(expected, expected.reverse(), ordered=False)[0] == "match"
    assert compare_frames(expected, expected.reverse(), ordered=True)[0] == "values"
    assert (
        compare_frames(expected, expected.cast(pl.Int32), ordered=False)[0] == "schema"
    )
    actual = pl.DataFrame({"n": [2, 1, None, 2]})
    assert compare_frames(expected, actual, ordered=False)[0] == "values"


def test_unverified_archive(tmp_path):
    pytest.importorskip("pyspark.sql.connect.proto")
    from .fixtures import queries

    archive = tmp_path / "not-spark.tar.gz"
    with tarfile.open(archive, "w:gz"):
        pass
    with pytest.raises(ValueError, match="unexpected Spark Connect fixture set"):
        list(queries(archive))


def test_normalized_plan():
    proto = pytest.importorskip("pyspark.sql.connect.proto")
    from .fixtures import normalize

    root = proto.Relation()
    root.project.input.common.plan_id = 9
    root.project.input.local_relation.schema = "struct<id:bigint,a:int,b:double>"
    func = root.project.expressions.add().unresolved_function
    func.function_name = "abs"
    func.arguments.add().unresolved_attribute.unparsed_identifier = "a"
    assert normalize(root) == ("math", "abs", None)
    assert root.project.input.common.plan_id == 9
    assert root.project.input.read.data_source.paths == ["basic.parquet"]
    assert (
        root.project.expressions[0].alias.expr.unresolved_function.function_name
        == "abs"
    )
    assert normalize(proto.Relation(read=proto.Read()))[2] is not None


def test_replay_baseline(tmp_path):
    proto = pytest.importorskip("pyspark.sql.connect.proto")
    cache = tmp_path / "cache"
    (cache / "plans").mkdir(parents=True)
    (cache / "results").mkdir()
    plan = proto.Plan(root=proto.Relation(range=proto.Range(end=2, step=1)))
    (cache / "plans/range.bin").write_bytes(plan.SerializeToString())
    pl.DataFrame({"id": [0, 1]}).write_ipc(cache / "results/range.arrow")
    manifest = {
        "version": CACHE_VERSION,
        "spark": SPARK_VERSION,
        "revision": SPARK_REVISION,
        "ansi": True,
        "cases": {"range": {"family": "relations", "op": "range", "ordered": True}},
    }
    (cache / "manifest.json").write_text(json.dumps(manifest))
    args = Namespace(
        cache=cache,
        report=tmp_path / "report.json",
        family=None,
        case="",
        raw=False,
        baseline=None,
        verbose=False,
    )
    assert replay(args) == 0
    args.baseline, args.report = args.report, None
    pl.DataFrame({"id": [1, 0]}).write_ipc(cache / "results/range.arrow")
    assert replay(args) == 1
    # Replacing an unsupported operator with a wrong result is not progress.
    baseline = json.loads(args.baseline.read_text())
    baseline["results"]["range"]["status"] = "unsupported"
    args.baseline.write_text(json.dumps(baseline))
    assert replay(args) == 1
    manifest["ansi"] = False
    (cache / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(SystemExit, match="different Spark captures"):
        replay(args)
