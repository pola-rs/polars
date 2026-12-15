"""Replay a trusted, read-only capture. No PySpark, JVM or network required."""

import json
from collections import Counter, defaultdict
from contextlib import chdir
from pathlib import Path

import polars as pl
from polars._plr import PyLazyFrame
from polars._utils.wrap import wrap_ldf
from polars.testing import assert_frame_equal

from . import CACHE_VERSION, SPARK_REVISION, SPARK_VERSION


def compare_frames(expected, actual, *, ordered):
    differences = []
    details = []
    if expected.schema != actual.schema:
        differences.append("schema")
        details.append(f"Spark: {expected.schema}, Polars: {actual.schema}")
    try:
        assert_frame_equal(
            expected,
            actual,
            check_row_order=ordered,
            check_dtypes=False,
            check_exact=True,
        )
    except AssertionError as exc:
        differences.append("values")
        details.append(str(exc))
    return "+".join(differences) or "match", "\n".join(details)


def run_one(name, case, raw):
    if not raw and "skip" in case:
        return "out_of_scope", case["skip"]
    directory = "raw" if raw else "plans"
    plan = Path(directory, f"{name}.bin").read_bytes()
    try:
        lf = wrap_ldf(PyLazyFrame.from_spark_plan(plan))
    except pl.exceptions.InvalidOperationError as exc:
        return "unsupported", str(exc)
    except pl.exceptions.PolarsError as exc:
        return "plan_error", str(exc)
    if raw:
        # Original fixtures include external data sources. Never resolve or execute them.
        return "translated", ""

    try:
        actual = lf.collect()
    except pl.exceptions.PolarsError as exc:
        if "error" in case:
            return "both_errored", f"Spark: {case['error']}, Polars: {exc}"
        return "polars_error", str(exc)
    if "error" in case:
        return "spark_error", case["error"]
    expected = pl.read_ipc(f"results/{name}.arrow")
    return compare_frames(expected, actual, ordered=case.get("ordered", False))


def summarize(results):
    counts = defaultdict(Counter)
    for row in results.values():
        counts[row["family"]][row["status"]] += 1
        counts["total"][row["status"]] += 1
    for family in [*sorted(set(counts) - {"total"}), "total"]:
        group = counts[family]
        summary = ", ".join(f"{key}={group[key]}" for key in sorted(group))
        print(f"{family:12} {group.total():4}  {summary}")
    total = counts["total"]
    if "out_of_scope" in total:
        print(
            f"Matched {total['match']} / {total.total() - total['out_of_scope']} in-scope cases"
        )


def replay(args):
    if not hasattr(PyLazyFrame, "from_spark_plan"):
        raise SystemExit("rebuild Polars with the polars-python/spark feature")
    path = args.cache / "manifest.json"
    if not path.is_file():
        raise SystemExit(f"missing {path}; run capture first")
    manifest = json.loads(path.read_text())
    cases = manifest.pop("cases")
    if (manifest["version"], manifest["revision"], manifest["spark"]) != (
        CACHE_VERSION,
        SPARK_REVISION,
        SPARK_VERSION,
    ):
        raise SystemExit("incompatible reference cache; generate a new capture")
    metadata = {**manifest, "raw": args.raw}
    print(f"Spark {manifest['spark']} ANSI={manifest['ansi']}, Polars {pl.__version__}")
    results = {}
    with chdir(args.cache):
        for name, case in cases.items():
            if args.raw and case["family"] == "edge":
                continue
            if args.case not in name or (args.family and args.family != case["family"]):
                continue
            try:
                status, detail = run_one(name, case, args.raw)
            except pl.exceptions.PanicException as exc:
                status, detail = "panic", str(exc)
            results[name] = {
                "family": case["family"],
                "op": case["op"],
                "status": status,
                "detail": detail,
            }
            if args.verbose or args.case:
                print(f"{name} ({case['op']}): {status} {detail}".rstrip())
    if not results:
        raise SystemExit("no matching cases")
    summarize(results)

    success = "translated" if args.raw else "match"
    passed = {name for name, row in results.items() if row["status"] == success}
    if args.baseline:
        baseline = json.loads(args.baseline.read_text())
        if metadata != baseline["metadata"]:
            raise SystemExit("cannot compare different Spark captures or modes")
        before = baseline["results"]
        if not results.keys() <= before.keys() or (
            not args.case and not args.family and before.keys() != results.keys()
        ):
            raise SystemExit("baseline does not cover this selection")
        changed = {
            name
            for name, row in results.items()
            if before[name]["status"] != row["status"]
        }
        print("New passes:", sorted(changed & passed))
        # A newly translated case with wrong values is not an improvement.
        regressions = changed - passed
        for name in sorted(regressions):
            print(f"{name}: {before[name]['status']} -> {results[name]['status']}")
        failed = bool(regressions)
    else:
        failed = any(
            row["status"] not in (success, "out_of_scope") for row in results.values()
        )
    if args.report:
        report = {"metadata": metadata, "results": results}
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    return int(failed or any(row["status"] == "panic" for row in results.values()))
