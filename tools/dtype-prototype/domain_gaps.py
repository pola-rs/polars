"""Audit Unsupported root observations in one completed shadow JSONL lane."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from shadow_triage import report_records

NO_CHILD = "child has no independent result"
NO_SCOPED_INPUT = "scoped input has no independent concrete dtype"
METADATA = {"dtype family outside the prototype", "unresolved dtype"}


def provenance(diagnostic):
    diagnostic = diagnostic or ""
    if diagnostic == NO_CHILD:
        return "blocked-child"
    if diagnostic.endswith(NO_SCOPED_INPUT):
        return "blocked-scoped-input"
    if diagnostic.startswith("#31386:"):
        return "known-fold-boundary"
    if diagnostic == "window payload shape is not independently known":
        return "unresolved-window-shape"
    if diagnostic.rsplit(": ", 1)[-1] in METADATA:
        return "concrete-metadata-boundary"
    return "other-resolver-refusal"


def blocked_inputs(node):
    inputs = node.get("inputs", [])
    if provenance(node.get("diagnostic")) == "blocked-scoped-input":
        match = re.match(r"operand\[(\d+)\]: ", node["diagnostic"])
        if match and (index := int(match[1])) < len(inputs):
            return inputs[index : index + 1]
    return inputs


def has_extension(dtype):
    if dtype == "Extension":
        return True
    if not isinstance(dtype, dict):
        return False
    if "Struct" in dtype:
        return any(has_extension(inner) for _, inner in dtype["Struct"])
    if "List" in dtype:
        return has_extension(dtype["List"])
    if "Array" in dtype:
        return has_extension(dtype["Array"][0])
    if "Map" in dtype:
        return any(map(has_extension, dtype["Map"]))
    return False


def blocking_reasons(node):
    if "unavailable" in node:
        return {f"capture: {node['unavailable']}"}
    if "float" in node:
        return {"capture: original float literal has no operand"}
    if "dtype" in node and node["dtype"] is None:
        return {"capture: column dtype unavailable"}
    for field in ("dtype", "series", "typed"):
        if has_extension(node.get(field)):
            return {"capture: extension metadata is excluded"}
    kind, diagnostic = node.get("diagnostic_kind"), node.get("diagnostic")
    if kind is not None:
        if provenance(diagnostic) in {"blocked-child", "blocked-scoped-input"}:
            found = set().union(*(blocking_reasons(x) for x in blocked_inputs(node)))
            return found or {"capture: blocker not recorded"}
        return {f"descendant {kind}: {diagnostic}"}
    return set()


def operand_tag(node):
    if "int" in node:
        return "IntLiteral"
    if "float" in node:
        return "FloatLiteral"
    for key in ("dtype", "typed", "series", "oracle"):
        if key in node:
            dtype = node[key]
            return next(iter(dtype), None) if isinstance(dtype, dict) else dtype
    return None


def audit(path, *, limit, operand_tags=False):
    all_outcomes = Counter()
    sources = Counter()
    causes = Counter()
    paths = Counter()
    reasons = Counter()
    blockers = Counter()
    matching = Counter()
    examples = {}
    domains = Counter()
    matched_domains = Counter()
    for nodeid, record in report_records(path, all_records=True):
        kind = record.get("diagnostic_kind")
        all_outcomes[kind or "typed"] += 1
        if kind != "Unsupported":
            continue
        original = record.get("source_path") or "(unattributed)"
        diagnostic = record.get("diagnostic")
        cause = provenance(diagnostic)
        key = (original, cause, diagnostic)
        sources[(record.get("source"), record.get("engine"))] += 1
        causes[cause] += 1
        paths[(original, cause)] += 1
        reasons[key] += 1
        if cause in {"blocked-child", "blocked-scoped-input"}:
            found = blocking_reasons(record)
            for why in found or {"capture: blocker not recorded"}:
                blockers[(cause, why)] += 1
        returned = record.get("plan_actual_matches") is True
        matching[key] += returned
        if operand_tags:
            domain = (
                *key,
                tuple(operand_tag(node) for node in record.get("inputs", [])),
            )
            domains[domain] += 1
            matched_domains[domain] += returned
        sample = {
            k: record.get(k)
            for k in ("inputs", "parameters", "scope", "phase", "planned", "actual")
        }
        rank = (not returned, len(json.dumps(sample)), len(nodeid or ""), nodeid or "")
        if key not in examples or rank < examples[key][0]:
            examples[key] = (rank, sample)

    result = {
        "root_observations": all_outcomes,
        "provenance": causes.most_common(),
        "source_engine": sources.most_common(),
        "by_original_path_and_provenance": paths.most_common(),
        "blocking_reasons_nonexclusive": blockers.most_common(),
        "by_path_provenance_diagnostic": [
            {
                "path": key[0],
                "provenance": key[1],
                "diagnostic": key[2],
                "events": count,
                "plan_actual_matched": matching[key],
                **(
                    {"example": {"nodeid": examples[key][0][-1], **examples[key][1]}}
                    if position < limit
                    else {}
                ),
            }
            for position, (key, count) in enumerate(reasons.most_common())
        ],
    }
    if operand_tags:
        result["by_operand_tags"] = [
            {
                "path": key[0],
                "provenance": key[1],
                "diagnostic": key[2],
                "operands": key[3],
                "events": count,
                "plan_actual_matched": matched_domains[key],
            }
            for key, count in domains.most_common()
        ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="completed detailed per-test .jsonl")
    parser.add_argument(
        "--limit", type=int, default=20, help="groups to show examples for"
    )
    parser.add_argument(
        "--operand-tags",
        action="store_true",
        help="include coarse original operand groups",
    )
    args = parser.parse_args()
    if args.report.suffix != ".jsonl":
        parser.error("requires a detailed .jsonl, not the summary JSON")
    if args.limit < 0:
        parser.error("--limit cannot be negative")
    print(
        json.dumps(
            audit(args.report, limit=args.limit, operand_tags=args.operand_tags),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
