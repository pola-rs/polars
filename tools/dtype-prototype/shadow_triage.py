"""Group local dtype-shadow report records without changing validation or exceptions."""

import argparse
import json
from collections import Counter
from pathlib import Path

FINDING_FLAGS = frozenset({"known", "unexpected", "observer-error"})
BOUNDARY_FIELDS = (
    "scope",
    "root_count",
    "source",
    "phase",
    "diagnostic_kind",
    "diagnostic",
    "oracle",
    "planned",
    "actual",
    "error",
    "plan_matches",
    "actual_matches",
    "plan_actual_matches",
)


def report_records(path, *, all_records=False):
    """Read summary findings or stream the companion report's per-test records."""
    with path.open(encoding="utf-8") as file:
        if path.suffix == ".jsonl":
            for number, line in enumerate(file, 1):
                try:
                    test = json.loads(line)
                    if not isinstance(test, dict) or not isinstance(
                        test.get("records"), list
                    ):
                        raise TypeError(
                            "expected a per-test object with a records list"
                        )
                    for record in test["records"]:
                        if not isinstance(record, dict):
                            raise TypeError("expected a shadow record object")
                        yield test.get("nodeid"), record
                except (TypeError, ValueError) as error:
                    raise ValueError(f"{path}:{number}: {error}") from error
        else:
            if all_records:
                raise ValueError(f"{path}: --all-records requires per-test .jsonl")
            try:
                report = json.load(file)
                if not isinstance(report, dict) or not isinstance(
                    report.get("findings"), list
                ):
                    raise TypeError("expected a summary object with a findings list")
                for record in report["findings"]:
                    if not isinstance(record, dict):
                        raise TypeError("expected a shadow record object")
                    yield record.get("nodeid"), record
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}: {error}") from error


def _operand(tree, columns):
    # Normalize observer labels only, not names inside a logical dtype or static option.
    node = {
        k: v for k, v in tree.items() if k not in ("aliases", "operation", "family")
    }
    if "column" in node:
        name = node["column"]
        node["column"] = columns.setdefault(name, len(columns))
    for key in ("inputs", "add"):
        if key in node:
            node[key] = [_operand(child, columns) for child in node[key]]
    if node.get("source_path") is None and "operation" in tree:
        node["unattributed_operation"] = tree["operation"]
    return node


def signature(record):
    """Keep ordered operands, unchanged dtype metadata, and the observed boundary."""
    columns = {}
    source_path = record.get("source_path")
    result = {
        "source_path": source_path,
        "parameters": record.get("parameters", {}),
        "inputs": [_operand(node, columns) for node in record.get("inputs", [])],
        "input_steps": record.get("input_steps") or [],
        **{field: record.get(field) for field in BOUNDARY_FIELDS},
    }
    if source_path is None:
        result["unattributed_operation"] = record.get("operation")
    return result


def disposition(record, outcomes):
    """Explain the observed disagreement without equating it with a root cause."""
    kind, phase = record.get("diagnostic_kind"), record.get("phase")
    error, source = record.get("error"), record.get("source")
    if "observer-error" in outcomes or kind in ("Internal", "Malformed"):
        return "observer-defect"
    if record.get("plan_actual_matches") is False:
        return "engine-result-divergence"
    if kind == "Invalid":
        if phase == "returned" and record.get("actual") is not None:
            return "rejected-but-returned"
        if record.get("planned") is not None:
            if source == "schema":
                return "rejected-plan-only"
            if (
                phase == "planned"
                and error not in (None, "IO", "OutOfBounds", "ListIndexOutOfBounds")
                and record.get("root_count") == 1
            ):
                return "late-static-rejection"
            return "rejected-with-field"
        return "rejected-without-field"
    if record.get("actual_matches") is False:
        return "oracle-result-disagreement"
    if record.get("plan_matches") is False:
        return (
            "oracle-plan-only-disagreement"
            if source == "schema"
            else "oracle-plan-disagreement"
        )
    if error:
        return "execution-error" if phase == "planned" else "planning-error"
    if "uncomparable-metadata" in outcomes:
        return "uncomparable-metadata"
    if source == "schema":
        return "plan-only"
    if kind == "Unsupported":
        return "unsupported"
    return "three-way" if "three-way" in outcomes else "other-observation"


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def summarize(records, *, all_records=False, statuses=(), limit=None):
    groups = {}
    counts = Counter()
    wanted = set(statuses)
    for nodeid, record in records:
        labels = record.get("outcomes")
        if not isinstance(labels, list) or not all(isinstance(s, str) for s in labels):
            raise ValueError("expected a record with classified outcomes")
        outcomes = set(labels)
        status = outcomes & FINDING_FLAGS
        if (wanted and not wanted & status) or (not all_records and not status):
            continue
        category = disposition(record, outcomes)
        fields = signature(record)
        key = (category, _json(fields))
        if key not in groups:
            groups[key] = {
                "count": 0,
                "category": category,
                "signature": fields,
                "engines": Counter(),
                "statuses": Counter(),
                "example_nodeid": None,
            }
        group = groups[key]
        group["count"] += 1
        group["engines"][record.get("engine") or "unrecorded"] += 1
        group["statuses"].update(status or {"not-a-finding"})
        example = group["example_nodeid"]
        if nodeid and (
            example is None or (len(nodeid), nodeid) < (len(example), example)
        ):
            group["example_nodeid"] = nodeid
        counts[category] += 1

    ordered = [
        group
        for _, group in sorted(
            groups.items(), key=lambda pair: (-pair[1]["count"], pair[0])
        )
    ]
    visible = ordered if limit is None else ordered[:limit]
    return {
        "record_count": counts.total(),
        "signature_count": len(groups),
        "categories": dict(sorted(counts.items())),
        "omitted_signatures": len(groups) - len(visible),
        "groups": visible,
    }


def render_text(report):
    yield f"{report['record_count']} records across {report['signature_count']} signatures"
    for category, count in sorted(
        report["categories"].items(), key=lambda e: (-e[1], e[0])
    ):
        yield f"  {count:>5}  {category}"
    for group in report["groups"]:
        sig = group["signature"]
        path = sig["source_path"] or f"(unattributed: {sig['unattributed_operation']})"
        boundary = "/".join(sig.get(k) or "?" for k in ("scope", "source", "phase"))
        steps = f" via {'/'.join(sig['input_steps'])}" if sig["input_steps"] else ""
        yield f"{group['count']} × {group['category']}  {path}  [{boundary}{steps}]"
        yield f"  params={_json(sig['parameters'])} inputs={_json(sig['inputs'])}"
        yield (
            f"  oracle={_json(sig['oracle'])} planned={_json(sig['planned'])} "
            f"actual={_json(sig['actual'])} error={_json(sig['error'])}"
        )
        if sig["diagnostic"]:
            yield f"  {sig['diagnostic_kind']}: {sig['diagnostic']}"
        yield (
            f"  engines={_json(group['engines'])} status={_json(group['statuses'])}"
            f" example={group['example_nodeid'] or '(unrecorded)'}"
        )
    if report["omitted_signatures"]:
        yield f"{report['omitted_signatures']} additional signatures omitted"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument(
        "--all-records", action="store_true", help="include non-findings from .jsonl"
    )
    parser.add_argument(
        "--status", choices=sorted(FINDING_FLAGS), action="append", default=[]
    )
    parser.add_argument(
        "--limit", type=int, help="cap displayed signatures (0: totals only)"
    )
    parser.add_argument("--format", choices=("text", "json"), default="text")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be nonnegative")
    records = (
        row
        for path in args.reports
        for row in report_records(path, all_records=args.all_records)
    )
    try:
        report = summarize(
            records,
            all_records=args.all_records,
            statuses=args.status,
            limit=args.limit,
        )
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    if args.format == "json":
        print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2))
    else:
        for line in render_text(report):
            print(line)


if __name__ == "__main__":
    main()
