"""List original DSL operation leaves without a standalone three-way witness."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from c0_inventory import ROOT, baseline, inventory, read_definitions
from c11_observations import NOT_THREE_WAY, summary_counts, validate_path

SCOPE_VERSION = 1
HISTORIC_C0_DSL_OPERATIONS = 456
ROLLING_CALLBACK = "Expr.Function.RollingExpr.Map"
GROUP_OUTPUT_WITNESS = "group-output-three-way"
NOT_STANDALONE = NOT_THREE_WAY | {GROUP_OUTPUT_WITNESS}
MISSING_OUTCOMES = (
    "plan-only",
    "no-plan",
    "no-result",
    "Invalid",
    "Unsupported",
    GROUP_OUTPUT_WITNESS,
)


def scope_paths(rows):
    source, sql, opaque, trust = set(), set(), set(), set()
    for row in rows:
        path, kind = row["path"], row["kind"]
        if not path.startswith("Expr."):
            continue
        if kind in {"op", "deferred-op"}:
            source.add(path)
            if path == "Expr.SubPlan" or path.startswith("Expr.Function.Sql."):
                sql.add(path)
            elif path.startswith("Expr.Function.Extension."):
                trust.add(path)
        if path == ROLLING_CALLBACK or (
            kind == "excluded" and row.get("reason", "").startswith("opaque")
        ):
            opaque.add(path)
    if ROLLING_CALLBACK not in opaque:
        raise ValueError(
            "Rolling callback delta no longer matches C0; review scope version"
        )
    return source, sql, opaque, trust


def detail_counts(lines, allowed):
    counts = defaultdict(Counter)
    unattributed = 0
    for index, line in enumerate(lines, 1):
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
                        isinstance(f, str) and f and f != "records" for f in flags
                    )
                ):
                    raise ValueError(f"{path}: expected classified outcome labels")
                flags = set(flags)
                if "three-way" in flags and (
                    record.get("source") != "collect"
                    or record.get("phase") != "returned"
                    or record.get("comparison") == "group_output"
                    or "typed" not in flags
                    or NOT_STANDALONE & flags
                ):
                    raise ValueError(f"{path}: not a standalone three-way record")
                counts[path]["records"] += 1
                counts[path].update(flags)
        except (TypeError, ValueError) as error:
            raise ValueError(f"line {index}: {error}") from error
    return counts, unattributed


def read_lane(path, allowed):
    try:
        with path.open(encoding="utf-8") as file:
            if path.suffix == ".jsonl":
                return detail_counts(file, allowed)
            counts, unattributed = summary_counts(json.load(file), allowed)
        for key, entry in counts.items():
            if (
                entry.get("three-way", 0) + entry.get(GROUP_OUTPUT_WITNESS, 0)
                > entry["records"]
            ):
                raise ValueError(
                    f"{key}: overlapping standalone and group-output counts"
                )
        return counts, unattributed
    except (OSError, TypeError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error


def missing_coverage(rows, reports):
    source, sql, opaque, trust = scope_paths(rows)
    in_scope = source - sql - opaque - trust
    allowed = source | opaque
    evidence = defaultdict(set)
    lanes = []
    for report in reports:
        counts, unattributed = read_lane(report, allowed)
        seen = {key for key, entry in counts.items() if entry["records"] > 0}
        for key in seen & in_scope:
            evidence[key].update(flag for flag, n in counts[key].items() if n > 0)
        lanes.append(
            {
                "artifact": str(report),
                "in_scope_paths_reported": len(seen & in_scope),
                "in_scope_paths_with_three_way": sum(
                    counts[key].get("three-way", 0) > 0 for key in seen & in_scope
                ),
                "in_scope_paths_with_group_output_three_way": sum(
                    counts[key].get(GROUP_OUTPUT_WITNESS, 0) > 0
                    for key in seen & in_scope
                ),
                "unattributed_records": unattributed,
            }
        )
    witnessed = {key for key, flags in evidence.items() if "three-way" in flags}
    missing = in_scope - witnessed
    return {
        "scope_version": SCOPE_VERSION,
        "historic_c0_dsl_operation_paths": HISTORIC_C0_DSL_OPERATIONS,
        "source_union_dsl_operation_paths": len(source),
        "source_detail_sha256": baseline(rows)["detail_sha256"],
        "scope_delta": {
            "sql_only": len(source & sql),
            "opaque_callbacks": len(source & opaque),
            "extension_trust_gated": len(source & trust),
        },
        "in_scope": {
            "operation_paths": len(in_scope),
            "paths_with_three_way": len(witnessed),
            "missing_count": len(missing),
            "missing": sorted(missing),
            "not_reported": sorted(missing - evidence.keys()),
            "reported_without_three_way": sorted(missing & evidence.keys()),
            "missing_with_outcome": {
                flag: sorted(
                    key for key in missing & evidence.keys() if flag in evidence[key]
                )
                for flag in MISSING_OUTCOMES
            },
        },
        "excluded": {"sql_only": sorted(sql), "plugin_or_callback": sorted(opaque)},
        "extension_trust_gated": sorted(trust),
        "lanes": lanes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--missing", nargs="+", required=True, type=Path, metavar="ARTIFACT"
    )
    args = parser.parse_args()
    try:
        rows = inventory(read_definitions(ROOT))
        report = missing_coverage(rows, args.missing)
    except (OSError, ValueError) as error:
        print(f"C42 coverage: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
