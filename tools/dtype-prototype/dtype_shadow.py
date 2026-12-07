"""Opt-in pytest plugin for synchronous, local covariance observations."""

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


@pytest.fixture
def covariance_report(request):
    import polars._plr as plr

    if not hasattr(plr, "_dtype_shadow_start"):
        pytest.fail("build the runtime with polars-python/dtype-shadow", pytrace=False)
    plr._dtype_shadow_start()

    @cache
    def finish():
        return json.loads(plr._dtype_shadow_finish())

    yield finish
    report = finish()
    counts = Counter()
    failures = []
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
            if kind not in {"Unsupported", "Invalid"} or (
                kind == "Invalid" and r["phase"] == "returned"
            ):
                failures.append(r)
        elif r["phase"] == "planning":
            counts["no-plan"] += 1
        elif r["phase"] == "planned":
            counts["plan-only"] += 1
            if r["oracle"] != r["planned"]:
                failures.append(r)
        elif r["planned"] is None or r["actual"] is None:
            counts["missing-field"] += 1
            failures.append(r)
        else:
            counts["three-way"] += 1
            if not r["oracle"] == r["planned"] == r["actual"]:
                failures.append(r)

    request.node.user_properties.append(("dtype-shadow", dict(counts)))
    minimum = request.config.getoption("--dtype-shadow-min-per-test", default=0)
    if failures or counts["three-way"] < minimum:
        pytest.fail(
            f"{request.node.nodeid}: dtype shadow {dict(counts)}, minimum={minimum}\n"
            + "\n".join(json.dumps(r) for r in failures),
            pytrace=False,
        )


@pytest.fixture(autouse=True)
def _activate_covariance_report(covariance_report):
    pass


def pytest_terminal_summary(terminalreporter):
    counts = Counter()
    for reports in terminalreporter.stats.values():
        for report in reports:
            if getattr(report, "when", None) == "teardown":
                for key, value in report.user_properties:
                    if key == "dtype-shadow":
                        counts.update(value)
    terminalreporter.write_line(f"dtype shadow: {dict(counts)}")
