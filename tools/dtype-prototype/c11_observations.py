"""Attribute shadow evidence only to explicit original DSL leaf paths."""

import json
from collections import Counter, defaultdict
from pathlib import Path

NOT_THREE_WAY = {
    "Invalid",
    "Unsupported",
    "no-plan",
    "plan-only",
    "no-result",
    "planning-error",
    "execution-error",
    "plan-mismatch",
    "actual-mismatch",
    "plan-actual-mismatch",
    "observer-error",
    "uncomparable-metadata",
}


def validate_path(path, allowed):
    if not isinstance(path, str) or path not in allowed:
        raise ValueError(f"{path!r} is not an attributable C0 DSL operation leaf")


def event_count(value):
    if type(value) is not int or value < 0:
        raise ValueError(f"expected a nonnegative event count, got {value!r}")
    return value


def summary_counts(report, allowed):
    if not isinstance(report, dict):
        raise TypeError("expected a shadow summary object")
    if "source_paths" not in report:
        if not isinstance(report.get("operations"), dict):
            raise ValueError("expected source_paths or a legacy operations summary")
        # A legacy aggregate (including a subset of findings) cannot identify roots.
        return {}, None
    counts = report["source_paths"]
    if not isinstance(counts, dict):
        raise TypeError("expected source_paths to be an object")
    for path, outcomes in counts.items():
        validate_path(path, allowed)
        if not isinstance(outcomes, dict):
            raise TypeError(f"{path}: expected an outcome object")
        records = event_count(outcomes.get("records"))
        for value in outcomes.values():
            if event_count(value) > records:
                raise ValueError(f"{path}: more outcomes than records")
        three = outcomes.get("three-way", 0)
        if three > outcomes.get("typed", 0) or any(
            three + outcomes.get(label, 0) > records for label in NOT_THREE_WAY
        ):
            raise ValueError(f"{path}: inconsistent three-way outcome counts")
    return counts, event_count(report.get("unattributed_records"))


def per_test_counts(lines, allowed):
    counts = defaultdict(Counter)
    unattributed = 0
    for number, line in enumerate(lines, 1):
        try:
            test = json.loads(line)
            if not isinstance(test, dict) or not isinstance(test.get("records"), list):
                raise TypeError("expected a per-test object with a records list")
            for record in test["records"]:
                if not isinstance(record, dict):
                    raise TypeError("expected a record object")
                path = record.get("source_path")
                if path is None:
                    unattributed += 1
                    continue
                validate_path(path, allowed)
                flags = record.get("outcomes")
                if (
                    not isinstance(flags, list)
                    or not flags
                    or not all(
                        isinstance(flag, str) and flag and flag != "records"
                        for flag in flags
                    )
                ):
                    raise ValueError(f"{path}: expected classified outcome labels")
                outcomes = set(flags)
                if "three-way" in outcomes and (
                    "typed" not in outcomes or NOT_THREE_WAY & outcomes
                ):
                    raise ValueError(f"{path}: inconsistent three-way outcome labels")
                counts[path]["records"] += 1
                counts[path].update(outcomes)
        except (TypeError, ValueError) as error:
            raise ValueError(f"line {number}: {error}") from error
    return counts, unattributed


def observations(path: Path, rows: list[dict]) -> dict:
    # These roots are observed only for independently bound payloads/layouts, not for
    # every window or evaluation context.
    scoped = {
        "Expr.Over",
        "Expr.Rolling",
        "Expr.Eval.List",
        "Expr.Eval.ListAgg",
        "Expr.Eval.Array",
        "Expr.Eval.ArrayAgg",
        "Expr.Eval.Cumulative",
        "Expr.StructEval.Select",
        "Expr.StructEval.WithFields",
        "Expr.Function.StructExpr.SelectFields",
    }
    allowed = {
        row["path"]
        for row in rows
        if row["path"].startswith("Expr.")
        and (
            row["kind"] == "op"
            or (
                row["kind"] == "deferred-op"
                and (
                    row["path"] in scoped
                    or row["path"].startswith("Expr.DataTypeFunction.")
                )
            )
        )
    }
    try:
        with path.open(encoding="utf-8") as file:
            if path.suffix == ".jsonl":
                counts, unattributed = per_test_counts(file, allowed)
            else:
                counts, unattributed = summary_counts(json.load(file), allowed)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error
    totals = Counter()
    for outcomes in counts.values():
        totals.update(outcomes)
    records = totals.pop("records", 0)
    return {
        "source_paths": counts,
        "outcomes": totals,
        "paths_seen": sum(entry["records"] > 0 for entry in counts.values()),
        "paths_with_three_way": sum(
            entry.get("three-way", 0) > 0 for entry in counts.values()
        ),
        "scoped_paths_with_three_way": sum(
            counts[path].get("three-way", 0) > 0 for path in scoped if path in counts
        ),
        "attributed_records": records,
        "unattributed_records": unattributed,
    }
