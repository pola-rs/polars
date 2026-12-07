"""Opt-in differential checking at synchronous local query boundaries."""

import json
import os
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

import pytest
from shadow_exceptions import known_exception


def pytest_addoption(parser):
    parser.addoption("--dtype-shadow-min-per-test", type=int, default=0)
    parser.addoption("--dtype-shadow-report-only", action="store_true")
    parser.addoption("--dtype-shadow-report", type=Path, metavar="PATH")
    parser.addoption("--dtype-shadow-require-comparisons", action="store_true")
    parser.addoption("--dtype-shadow-require-family", action="append", default=[])


@pytest.fixture
def shadow_report():
    import polars._plr as plr

    if not hasattr(plr, "_dtype_shadow_start"):
        pytest.fail("build the runtime with polars-python/dtype-shadow", pytrace=False)
    plr._dtype_shadow_start()

    @cache
    def finish():
        return json.loads(plr._dtype_shadow_finish())

    try:
        yield finish
    finally:
        finish()


def classify(r):
    """Keep the resolver decision separate from what planning/execution observed."""
    counts = Counter()
    kind, phase = r["diagnostic_kind"], r["phase"]
    counts[kind or "typed"] += 1
    if phase == "planning":
        counts["no-plan"] += 1
    elif r["source"] == "schema":
        counts["plan-only"] += 1
    elif phase == "planned":
        counts["no-result"] += 1
    if r["error"]:
        counts[f"{'execution' if phase == 'planned' else 'planning'}-error"] += 1
        if r["error"] == "IO":
            counts["io-error"] += 1
        elif r["error"] == "ListIndexOutOfBounds":
            counts["query-value-error"] += 1

    if kind not in (None, "Invalid", "Unsupported"):
        counts["observer-error"] += 1
    for pair, field, observed in (
        ("plan", "planned", phase != "planning"),
        ("actual", "actual", phase == "returned"),
    ):
        if r[f"{pair}_matches"] is False or (
            kind == "Invalid" and r[field] is not None
        ):
            counts[f"{pair}-mismatch"] += 1
        if kind is None and observed and r[f"{pair}_matches"] is None:
            if r[field] is None:
                counts["observer-error"] += 1
            else:
                counts["uncomparable-metadata"] += 1
    if r.get("plan_actual_matches") is False:
        counts["plan-actual-mismatch"] += 1
    if r["plan_matches"] is True and r["actual_matches"] is True:
        outcome = (
            "group-output-three-way"
            if r.get("comparison") == "group_output"
            else "three-way"
        )
        counts[outcome] += 1
    if any(
        counts[key]
        for key in ("plan-mismatch", "actual-mismatch", "plan-actual-mismatch")
    ):
        reference = known_exception(r)
        if reference:
            r["exception"] = reference
        counts["known" if reference else "unexpected"] += 1
    return counts


@pytest.fixture(autouse=True)
def _check_shadow(request, shadow_report):
    yield
    raw = shadow_report()
    counts = Counter()
    if not raw["collects"]:
        counts["tests-without-local-collect"] += 1
    if not raw["collects"] and not raw["schemas"]:
        counts["tests-without-query"] += 1
    counts["auto-streaming-bypasses"] += raw["auto_streaming_bypasses"]
    by_operation = defaultdict(Counter)
    by_family = defaultdict(Counter)
    records = []
    failures = []
    get = request.config.getoption
    for total, calls in (
        ("collects", raw["records"]),
        ("schemas", raw["schema_records"]),
    ):
        counts[total] += raw[total]
        counts[f"{total}-without-records"] += raw[total] - len(
            {r["query"] for r in calls}
        )
        for r in calls:
            outcome = classify(r)
            r["outcomes"] = list(outcome)
            by_operation[r["operation"]].update(outcome)
            by_family[r["family"]].update(outcome)
            counts.update(outcome)
            if outcome["observer-error"] or (
                not get("--dtype-shadow-report-only") and outcome["unexpected"]
            ):
                failures.append(r)
            if (
                get("--dtype-shadow-report")
                or outcome["unexpected"]
                or outcome["known"]
                or outcome["observer-error"]
            ):
                records.append(r)
    minimum = get("--dtype-shadow-min-per-test")
    if counts["three-way"] < minimum:
        counts["below-minimum"] += 1
    # Plain JSON containers also travel on xdist's teardown TestReport.
    request.node.user_properties.append(
        (
            "dtype-shadow",
            {
                "counts": dict(counts),
                "operations": {k: dict(v) for k, v in by_operation.items()},
                "families": {k: dict(v) for k, v in by_family.items()},
                "records": records,
            },
        )
    )
    if failures or counts["below-minimum"]:
        pytest.fail(
            f"{request.node.nodeid}: dtype shadow {dict(counts)}, minimum={minimum}\n"
            + "\n".join(json.dumps(r) for r in failures),
            pytrace=False,
        )


def pytest_configure(config):
    if not hasattr(config, "workerinput"):
        config.pluginmanager.register(SessionReport(config), "dtype-shadow-report")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_logreport(report):
    result = yield
    # xdist has sent the report and the controller has streamed it to JSONL.
    # Pytest's terminal reporter retains these same TestReports through session end.
    if report.when == "teardown":
        for key, data in report.user_properties:
            if key == "dtype-shadow":
                data["records"] = [
                    r
                    for r in data["records"]
                    if {"known", "unexpected", "observer-error"}.intersection(
                        r["outcomes"]
                    )
                ]
    return result


class SessionReport:
    def __init__(self, config):
        self.config = config
        self.counts = Counter()
        self.operations = defaultdict(Counter)
        self.families = defaultdict(Counter)
        self.source_paths = defaultdict(Counter)
        self.unattributed_records = 0
        self.gaps = []
        self.active_tests = set()
        self.findings = []
        self.path = config.getoption("--dtype-shadow-report")
        self.details = None

    def pytest_sessionstart(self):
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.details = Path(f"{self.path}.jsonl").open("w", encoding="utf-8")

    def pytest_runtest_logreport(self, report):
        if report.failed:
            self.counts[f"pytest-{report.when}-failed"] += 1
        worker = getattr(report, "worker_id", "local")
        key = (worker, report.nodeid)
        if report.when == "call":
            self.active_tests.add(key)
        if report.when != "teardown":
            return
        ran = key in self.active_tests
        self.active_tests.discard(key)
        for key, data in report.user_properties:
            if key != "dtype-shadow":
                continue
            self.counts.update(data["counts"])
            for name, counts in data["operations"].items():
                self.operations[name].update(counts)
            for name, counts in data["families"].items():
                self.families[name].update(counts)
            identity = {
                "nodeid": report.nodeid,
                "worker": worker,
            }
            if self.details:
                self.details.write(json.dumps(identity | data) + "\n")
            for r in data["records"]:
                if self.details:
                    if (path := r.get("source_path")) is None:
                        self.unattributed_records += 1
                    else:
                        self.source_paths[path]["records"] += 1
                        self.source_paths[path].update(r["outcomes"])
                if {"known", "unexpected", "observer-error"}.intersection(
                    r["outcomes"]
                ):
                    self.findings.append(identity | r)
            break
        else:
            self.counts["tests-without-session"] += 1
            if ran:
                self.counts["lost-test-session"] += 1
                self.gaps.append(
                    f"{worker} {report.nodeid}: missing teardown observations"
                )

    def pytest_sessionfinish(self, session):
        if self.details:
            self.details.close()
        for worker, nodeid in sorted(self.active_tests):
            self.gaps.append(f"{worker} {nodeid}: missing teardown report")
        get = self.config.getoption
        if get("--dtype-shadow-require-comparisons") and not self.counts["three-way"]:
            self.gaps.append("no complete comparisons")
        for family in get("--dtype-shadow-require-family"):
            if not self.families[family]["three-way"]:
                self.gaps.append(f"no complete comparisons in {family}")
        if self.path:
            self.path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "affinity": os.environ.get("POLARS_ENGINE_AFFINITY", "auto"),
                        "report_only": get("--dtype-shadow-report-only"),
                        "counts": self.counts,
                        "operations": self.operations,
                        "families": self.families,
                        "source_paths": self.source_paths,
                        "unattributed_records": self.unattributed_records,
                        "coverage_errors": self.gaps,
                        "findings": self.findings,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
        # A test's xfail marker must not mask a shadow teardown discrepancy.
        if session.exitstatus == pytest.ExitCode.OK and (
            self.gaps
            or self.counts["below-minimum"]
            or self.counts["observer-error"]
            or (not get("--dtype-shadow-report-only") and self.counts["unexpected"])
        ):
            session.exitstatus = pytest.ExitCode.TESTS_FAILED

    def pytest_terminal_summary(self, terminalreporter):
        if self.config.getoption("--dtype-shadow-report-only"):
            for finding in self.findings:
                terminalreporter.write_line(json.dumps(finding))
        terminalreporter.write_line(f"dtype shadow: {dict(self.counts)}")
        for gap in self.gaps:
            terminalreporter.write_line(f"dtype shadow: {gap}")
