import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import dtype_shadow


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({}, "#31298"),
        ({"engine": "gpu"}, None),
        ({"scope": "group_by"}, None),
        ({"root_count": 2}, None),
        ({"aliases": ["out", "intermediate"]}, None),
        ({"parameters": {"recast": True}}, None),
        ({"actual": "List(Int64)"}, None),
        ({"inputs": [{"int": "700"}, {"column": "x", "dtype": "UInt8"}]}, None),
    ],
)
def test_known_exception_is_exact(change, expected):
    record = {
        "operation": "concat_list",
        "inputs": [{"column": "x", "dtype": "UInt8"}, {"int": "700"}],
        "parameters": {},
        "output": "out",
        "scope": "select",
        "root_count": 1,
        "aliases": ["out"],
        "engine": "streaming",
        "phase": "returned",
        "source": "collect",
        "diagnostic_kind": None,
        "diagnostic": None,
        "oracle": "List(UInt16)",
        "planned": "List(UInt16)",
        "actual": "List(Int32)",
        "plan_matches": True,
        "actual_matches": False,
        "plan_actual_matches": False,
        "error": None,
    }
    assert dtype_shadow.known_exception(record | change) == expected


def test_native_identity_not_display_text():
    # Domains can share a human-facing label. Disagreement is decided in Rust.
    r = dict(
        phase="returned",
        source="collect",
        error=None,
        diagnostic_kind=None,
        oracle="Enum([...])",
        planned="Enum([...])",
        actual="Enum([...])",
        plan_matches=True,
        actual_matches=False,
        plan_actual_matches=False,
    )
    outcome = dtype_shadow.classify(r)
    assert outcome["unexpected"] == outcome["actual-mismatch"] == 1
    assert not outcome["three-way"]


def test_rejection_does_not_claim_query_failure_was_static():
    r = dict(
        phase="planned",
        source="collect",
        error="Other",
        diagnostic_kind="Invalid",
        oracle=None,
        planned="Int32",
        actual=None,
        plan_matches=None,
        actual_matches=None,
    )
    outcome = dtype_shadow.classify(r)
    assert outcome["Invalid"] == outcome["plan-mismatch"] == outcome["unexpected"] == 1
    assert outcome["execution-error"] == outcome["no-result"] == 1
    assert not outcome["actual-mismatch"]


def test_missing_worker_payload_is_not_a_skipped_setup():
    options = {
        "--dtype-shadow-report": None,
        "--dtype-shadow-report-only": True,
        "--dtype-shadow-require-comparisons": True,
        "--dtype-shadow-require-family": [],
    }
    reporter = dtype_shadow.SessionReport(SimpleNamespace(getoption=options.get))
    reporter.counts["three-way"] = 2  # A different worker met the aggregate minimum.
    report = SimpleNamespace(
        nodeid="skipped",
        worker_id="gw1",
        failed=False,
        when="teardown",
        user_properties=[],
    )
    reporter.pytest_runtest_logreport(report)
    assert not reporter.gaps
    report.nodeid = "ran-without-observations"
    report.when = "call"
    reporter.pytest_runtest_logreport(report)
    report.when = "teardown"
    reporter.pytest_runtest_logreport(report)
    session = SimpleNamespace(exitstatus=pytest.ExitCode.OK)
    reporter.pytest_sessionfinish(session)
    assert session.exitstatus == pytest.ExitCode.TESTS_FAILED
    assert reporter.gaps == [
        "gw1 ran-without-observations: missing teardown observations"
    ]


@pytest.mark.parametrize(
    ("flags", "expected_status", "fixture_error"),
    [
        (
            ["--dtype-shadow-report-only", "--dtype-shadow-require-family", "literal"],
            0,
            False,
        ),
        ([], 1, False),
        (["--dtype-shadow-report-only"], 1, True),
        (
            [
                "--dtype-shadow-report-only",
                "--dtype-shadow-require-family",
                "covariance",
            ],
            1,
            False,
        ),
    ],
)
def test_worker_reports_gate_without_terminal(
    tmp_path, flags, expected_status, fixture_error
):
    source = """
import pytest
import polars as pl

@pytest.fixture
def cleanup():
    yield
    if FIXTURE_ERROR:
        raise ValueError("unrelated cleanup error")

def test_good():
    lf = pl.LazyFrame({"f": [2.0]}, schema={"f": pl.Float32})
    assert lf.select(pl.col("f") / 2).collect()["f"].item() == 1

def test_new_disagreement(cleanup):
    lf = pl.LazyFrame({"x": [1]}, schema={"x": pl.UInt8})
    assert lf.select(out=pl.concat_list("x", pl.lit(701))).collect()["out"].to_list() == [[1, 701]]
"""
    (tmp_path / "test_probe.py").write_text(
        source.replace("FIXTURE_ERROR", str(fixture_error))
    )
    (tmp_path / "conftest.py").write_text("""
reports = []
def pytest_runtest_logreport(report):
    if report.when == "teardown":
        reports.append(report)

def pytest_sessionfinish():
    for report in reports:
        for key, data in report.user_properties:
            if key == "dtype-shadow":
                assert all("three-way" not in r["outcomes"] for r in data["records"])
""")
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-n",
        "2",
        "-p",
        "no:terminal",
        "-p",
        "dtype_shadow",
        "--dtype-shadow-require-comparisons",
        "--dtype-shadow-report",
        "summary.json",
        *flags,
        "test_probe.py",
    ]
    env = os.environ | {
        "PYTHONPATH": str(Path(__file__).parent.resolve()),
        "PYTEST_ADDOPTS": "",
    }
    proc = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert proc.returncode == expected_status, (proc.stdout, proc.stderr)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["counts"]["unexpected"] == 1
    assert summary["counts"]["three-way"] == 1
    assert summary["operations"]["concat_list"]["plan-actual-mismatch"] == 1
    assert summary["families"]["literal"]["three-way"] == 1
    division = summary["source_paths"]["Expr.BinaryExpr.TrueDivide"]
    assert division["records"] == division["three-way"] == 1
    assert summary["source_paths"]["Expr.Function.ListExpr.Concat"]["unexpected"] == 1
    assert summary["unattributed_records"] == 0
    if fixture_error:
        assert summary["counts"]["pytest-teardown-failed"] == 1
    (finding,) = summary["findings"]
    assert finding["nodeid"].endswith("::test_new_disagreement")
    assert finding["query"] == 1 and finding["worker"].startswith("gw")
    details = (tmp_path / "summary.json.jsonl").read_text().splitlines()
    assert len(details) == 2
    assert any(
        "three-way" in r["outcomes"]
        for line in details
        for r in json.loads(line)["records"]
    )
