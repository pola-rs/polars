"""Verify the direct-column constructor slices on the full-dtype rt32 profile."""

import argparse
import json
import re
import sys
from pathlib import Path

import tree_sitter_rust
from c0_inventory import (
    ROOT,
    baseline,
    cfg_items,
    declarations,
    inventory,
    read_definitions,
)
from c11_observations import validate_path
from c42_coverage import NOT_STANDALONE, scope_paths
from shadow_triage import report_records
from tree_sitter import Language, Parser

DTYPE_SOURCE = Path("crates/polars-core/src/datatypes/dtype.rs")
EXCLUDED = {
    "Object": "outside built-in metadata admission",
    "Extension": "outside trusted built-in metadata admission",
    "Union": "variant metadata not yet admitted by the shadow checker",
    "Unknown": "not a concrete constructor",
}
# Slice policy, not a second operation inventory.
MASKS = frozenset({"Expr.Function.Boolean.IsNull", "Expr.Function.Boolean.IsNotNull"})
SHIFT = "Expr.Function.Shift"
COUNT = "Expr.Agg.Count"
NULL_COUNT = "Expr.Function.NullCount"
PATHS = MASKS | {"Expr.Function.Reverse", SHIFT, COUNT, NULL_COUNT}
SHIFT_WITNESSES = ("1", "-1")


def admitted_constructors(root):
    parser = Parser(Language(tree_sitter_rust.language()))
    tree = parser.parse((root / DTYPE_SOURCE).read_bytes())
    if tree.root_node.has_error:
        raise ValueError(f"{DTYPE_SOURCE}: Rust source parse error")
    (enum,) = [
        item
        for item, _ in declarations(tree.root_node)
        if item.type == "enum_item"
        and item.child_by_field_name("name").text == b"DataType"
    ]
    variants = {}
    for variant, _ in cfg_items(enum.child_by_field_name("body")):
        if variant.type != "enum_variant":
            raise ValueError(f"unexpected DataType AST node: {variant.type}")
        name = variant.child_by_field_name("name").text.decode()
        if name in variants:
            raise ValueError(f"duplicate DataType constructor: {name}")
        variants[name] = variant.child_by_field_name("body") is not None
    admitted = {
        name: params for name, params in variants.items() if name not in EXCLUDED
    }
    if not EXCLUDED.keys() <= variants.keys() or len(admitted) != 29:
        raise ValueError("the 29-constructor slice changed; review its scope")
    return admitted


def constructor(dtype, admitted):
    if isinstance(dtype, dict) and len(dtype) == 1:
        (name,) = dtype
        if admitted.get(name) is True and dtype[name] is not None:
            return name
    if isinstance(dtype, str):
        if admitted.get(dtype) is False:
            return dtype
        # The native report retains a compact tag for primitive numeric Lists.
        if (match := re.fullmatch(r"List\(((?:U?Int|Float)[0-9]+)\)", dtype)) and (
            admitted.get("List") is True and admitted.get(match[1]) is False
        ):
            return "List"
    return None


def witness_key(record, engine, admitted):
    path = record.get("source_path")
    if path not in PATHS or any(
        record.get(field) != value
        for field, value in {
            "scope": "select",
            "engine": engine,
            "source": "collect",
            "phase": "returned",
        }.items()
    ):
        return None
    params = record.get("parameters")
    if path == COUNT:
        if (
            not isinstance(params, dict)
            or params.keys() != {"include_nulls"}
            or type(params["include_nulls"]) is not bool
        ):
            return None
        include_nulls = params["include_nulls"]
    else:
        if params != {}:
            return None
        include_nulls = None
    if (
        any(
            record.get(k) is not None
            for k in ("error", "diagnostic", "diagnostic_kind")
        )
        or record.get("comparison") is not None
        or record.get("expansion_index") is not None
        or record.get("input_steps")
        or record.get("name_wrappers")
        or not isinstance(record.get("output"), str)
        or any(
            record.get(flag) is not True
            for flag in ("plan_matches", "actual_matches", "plan_actual_matches")
        )
    ):
        return None
    flags = set(record.get("outcomes") or ())
    if not {"typed", "three-way"} <= flags or flags & (
        NOT_STANDALONE | {"known", "unexpected"}
    ):
        return None
    args = record.get("inputs")
    if not isinstance(args, list) or len(args) != (2 if path == SHIFT else 1):
        return None
    column = args[0]
    if (
        not isinstance(column, dict)
        or column.keys() != {"column", "dtype"}
        or not isinstance(column["column"], str)
        or (kind := constructor(column["dtype"], admitted)) is None
    ):
        return None
    offset = None
    if path == SHIFT:
        offset = next((n for n in SHIFT_WITNESSES if args[1] == {"int": n}), None)
        if offset is None:
            return None
    expected = column["dtype"]
    if path in MASKS:
        expected = "Boolean"
    elif path in (COUNT, NULL_COUNT):
        expected = "UInt32"
    if any(record.get(field) != expected for field in ("oracle", "planned", "actual")):
        return None
    return path, include_nulls, kind, offset


def read_lane(summary_path, affinity, admitted):
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if (
        summary_path.suffix != ".json"
        or not isinstance(summary, dict)
        or summary.get("affinity") != affinity
    ):
        raise ValueError(
            f"{summary_path}: expected a {affinity} summary with a JSONL sidecar"
        )
    counts = summary["counts"]
    if (
        summary.get("report_only") is not False
        or summary.get("coverage_errors") != []
        or any(
            n
            for k, n in counts.items()
            if k.endswith("-failed") or k in {"unexpected", "observer-error"}
        )
    ):
        raise ValueError(f"{summary_path}: expected a passing strict lane")
    detail_path = Path(f"{summary_path}.jsonl")
    evidence = {}
    for nodeid, record in report_records(detail_path, all_records=True):
        if not isinstance(nodeid, str):
            raise ValueError(f"{detail_path}: missing test ID")
        if key := witness_key(record, affinity, admitted):
            evidence.setdefault(
                key,
                {
                    "nodeid": nodeid,
                    "query": record["query"],
                    "root_index": record["root_index"],
                    "inputs": record["inputs"],
                    "parameters": record["parameters"],
                },
            )

    missing = []
    witnessed = {}
    cases = [
        (path, mode)
        for path in sorted(PATHS)
        for mode in ((False, True) if path == COUNT else (None,))
    ]
    for path, mode in cases:
        label = path if mode is None else f"{path}[include_nulls={json.dumps(mode)}]"
        witnessed[label] = {}
        for kind in sorted(admitted):
            offsets = SHIFT_WITNESSES if path == SHIFT else (None,)
            absent = [x for x in offsets if (path, mode, kind, x) not in evidence]
            if absent:
                gap = {"path": path, "constructor": kind}
                if path == SHIFT:
                    gap["missing_offsets"] = absent
                if mode is not None:
                    gap["parameters"] = {"include_nulls": mode}
                missing.append(gap)
                continue
            witnessed[label][kind] = [evidence[path, mode, kind, x] for x in offsets]
    return {
        "affinity": affinity,
        "detail": str(detail_path),
        "required_cells": len(cases) * len(admitted),
        "witnessed_cells": sum(map(len, witnessed.values())),
        "missing": missing,
        "witnesses": witnessed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--in-memory", type=Path, required=True, help="strict summary JSON"
    )
    parser.add_argument(
        "--streaming", type=Path, required=True, help="strict summary JSON"
    )
    args = parser.parse_args()
    try:
        rows = inventory(read_definitions(ROOT))
        source, sql, opaque, trust = scope_paths(rows)
        for path in PATHS:
            validate_path(path, source - sql - opaque - trust)
        admitted = admitted_constructors(ROOT)
        lanes = [
            read_lane(summary, affinity, admitted)
            for summary, affinity in (
                (args.in_memory, "in-memory"),
                (args.streaming, "streaming"),
            )
        ]
    except (OSError, KeyError, TypeError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "slice_version": 2,
                "profile": "runtime-32/full-dtype+timezones",
                "source_detail_sha256": baseline(rows)["detail_sha256"],
                "dtype_source": str(DTYPE_SOURCE),
                "constructors": sorted(admitted),
                "excluded": EXCLUDED,
                "lanes": lanes,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return int(any(lane["missing"] for lane in lanes))


if __name__ == "__main__":
    sys.exit(main())
