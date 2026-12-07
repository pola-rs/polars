"""Opt-in pytest plugin for synchronous local dtype observations."""

import json
from collections import Counter
from functools import cache

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--dtype-shadow-min-per-test",
        type=int,
        default=0,
        help="Require this many complete comparisons in each selected test.",
    )
    parser.addoption(
        "--dtype-shadow-report-only",
        action="store_true",
        help="Print dtype disagreements for triage instead of failing teardown.",
    )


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


@pytest.fixture(autouse=True)
def _check_shadow(request, shadow_report):
    yield
    report = shadow_report()
    counts = Counter()
    failures = []
    disagreements = []
    records = report["records"]
    if report["collects"] == 0:
        counts["tests-without-local-collect"] += 1
    counts["collects-without-records"] = report["collects"] - len(
        {r["query"] for r in records}
    )
    for r in records:
        kind = r["diagnostic_kind"]
        if kind is not None:
            counts[kind] += 1
            if kind not in {"Unsupported", "Invalid"}:
                failures.append(r)
            elif kind == "Invalid" and r["phase"] == "returned":
                disagreements.append(r)
            elif (
                None not in (r["planned"], r["actual"]) and r["planned"] != r["actual"]
            ):
                # Even without an oracle, independently observed fields can disagree.
                disagreements.append(r)
        elif r["phase"] == "planning":
            counts["no-plan"] += 1
        elif r["phase"] == "planned":
            counts["plan-only"] += 1
            if r["planned"] is None:
                failures.append(r)
            elif r["oracle"] != r["planned"]:
                disagreements.append(r)
        elif r["planned"] is None or r["actual"] is None:
            counts["missing-field"] += 1
            failures.append(r)
        else:
            counts["three-way"] += 1
            if not r["oracle"] == r["planned"] == r["actual"]:
                disagreements.append(r)

    counts["disagreements"] = len(disagreements)
    if disagreements and request.config.getoption("--dtype-shadow-report-only"):
        request.node.user_properties.append(("dtype-shadow-triage", disagreements))
    else:
        failures.extend(disagreements)
    request.node.user_properties.append(("dtype-shadow", dict(counts)))
    minimum = request.config.getoption("--dtype-shadow-min-per-test", default=0)
    if failures or counts["three-way"] < minimum:
        pytest.fail(
            f"{request.node.nodeid}: dtype shadow {dict(counts)}, minimum={minimum}\n"
            + "\n".join(json.dumps(r) for r in failures),
            pytrace=False,
        )


def pytest_terminal_summary(terminalreporter):
    counts = Counter()
    for reports in terminalreporter.stats.values():
        for report in reports:
            if getattr(report, "when", None) == "teardown":
                for key, value in report.user_properties:
                    if key == "dtype-shadow":
                        counts.update(value)
                    elif key == "dtype-shadow-triage":
                        for record in value:
                            terminalreporter.write_line(
                                f"{report.nodeid}: {json.dumps(record)}"
                            )
    terminalreporter.write_line(f"dtype shadow: {dict(counts)}")
