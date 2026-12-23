"""Inventory the source-declared Polars expression surface, independent of Cargo cfg."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import tree_sitter_rust
from c11_observations import observations
from tree_sitter import Language, Node, Parser

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PLAN = Path("crates/polars-plan/src")
NAMESPACE_DIRS = tuple(
    PLAN / p for p in ("dsl/expr", "dsl/function_expr", "plans/aexpr/function_expr")
)
EXTERNAL = (
    Path("crates/polars-defs/src/expr.rs"),
    Path("crates/polars-core/src/chunked_array/ops/mod.rs"),
    Path("crates/polars-core/src/chunked_array/ops/binning.rs"),
)
ROOTS = ("Expr", "AExpr")
BASELINE = HERE / "c0_baseline.json"
# These change parameters, input binding, or implementation details, not the operation selector.
NON_NAMESPACES = {
    "AExprSorted",
    "ClosedInterval",
    "ClosedWindow",
    "DataTypeExpr",
    "DataTypeSelector",
    "DateRangeArgs",
    "DslPlan",
    "Excluded",
    "ExprFn",
    "FractionSpec",
    "InterpolationMethod",
    "LazySerde",
    "LiteralValue",
    "MinMaxByOrder",
    "PlanCallback",
    "PluginLib",
    "RankMethod",
    "RenameAliasFn",
    "ReshapeDimension",
    "Roll",
    "RoundMode",
    "RowEncodingOutputType",
    "RowEncodingVariant",
    "Selector",
    "UnicodeForm",
    "UnionMatchCapture",
    "WindowMapping",
}
EXCLUDED = {
    "Expr.Alias": "output name only",
    "Expr.KeepName": "output name only",
    "Expr.RenameAlias": "output name only",
    "Expr.Display": "display fallback, not an expression",
    "Expr.AnonymousFunction": "opaque UDF",
    "Expr.PipeWithDtype": "opaque plan callback",
    "AExpr.AnonymousFunction": "opaque UDF",
    "AExpr.AnonymousAgg": "opaque streaming UDF",
    **{
        f"{root}.Function.{name}": "opaque plugin or callback"
        for root in ROOTS
        for name in (
            "FfiPlugin",
            "FoldHorizontal",
            "ReduceHorizontal",
            "CumFoldHorizontal",
            "CumReduceHorizontal",
            "StructExpr.MapFieldNames",
        )
    },
}
DEFERRED_FORMS = {
    "Expr.Column": "schema binding",
    "Expr.Selector": "expression expansion",
    "Expr.Literal": "literal origin and materialization",
    "Expr.Element": "evaluation scope",
    "Expr.Field": "struct evaluation scope",
    "AExpr.Column": "schema binding",
    "AExpr.Literal": "literal origin and materialization",
    "AExpr.Element": "evaluation scope",
    "AExpr.EvalColumn": "evaluation scope",
    "AExpr.StructField": "struct evaluation scope",
    "AExpr.UnionMatchInput": "union match scope",
}
DEFERRED_OPS = {
    "Expr.DataTypeFunction": "dtype expressions and metadata evaluation",
    "Expr.Function.Sql": "SQL-specific frontend semantics",
    "Expr.Function.StructExpr.SelectFields": "expression expansion",
    "Expr.SubPlan": "plan and scope boundary",
    "AExpr.Function.DynamicPred": "internal predicate planning",
    "AExpr.Function.DynamicSkipBatch": "internal predicate planning",
    "AExpr.Function.Fused": "optimizer-generated operation",
    **{
        f"{root}.{form}": "scope and shape dependent"
        for root in ROOTS
        for form in ("Over", "Rolling", "Eval", "StructEval", "UnionMatch")
    },
}


@dataclass(frozen=True)
class Definition:
    source: Path
    node: Node
    cfg: tuple[str, ...]


def is_namespace_source(source: Path) -> bool:
    return any(source.is_relative_to(directory) for directory in NAMESPACE_DIRS)


def tokens(node: Node) -> list[str]:
    if node.type in {"line_comment", "block_comment"}:
        return []
    if not node.children or node.type in {"string_literal", "raw_string_literal"}:
        return [node.text.decode()]
    return [token for child in node.children for token in tokens(child)]


def cfg_items(node: Node):
    """Rust attributes are siblings of the declarations they govern."""
    attrs = []
    for child in node.named_children:
        if child.type in {"line_comment", "block_comment"}:
            continue
        if child.type == "attribute_item":
            parts = tokens(child)
            if parts[2] == "cfg" or (parts[2] == "cfg_attr" and "cfg" in parts[3:]):
                attrs.append(" ".join(parts))
            continue
        yield child, tuple(attrs)
        attrs.clear()


def declarations(node: Node, cfg=()):
    for item, attrs in cfg_items(node):
        if item.type in {"enum_item", "struct_item", "type_item"}:
            yield item, cfg + attrs
        elif item.type == "mod_item" and (body := item.child_by_field_name("body")):
            yield from declarations(body, cfg + attrs)


def read_definitions(root: Path) -> dict[str, list[Definition]]:
    parser = Parser(Language(tree_sitter_rust.language()))
    definitions = defaultdict(list)
    for source in sorted([*(root / PLAN).rglob("*.rs"), *(root / p for p in EXTERNAL)]):
        relative = source.relative_to(root)
        tree = parser.parse(source.read_bytes())
        if tree.root_node.has_error and is_namespace_source(relative):
            raise ValueError(f"{relative}: Rust source parse error")
        for item, cfg in declarations(tree.root_node):
            name = item.child_by_field_name("name").text.decode()
            definitions[name].append(Definition(relative, item, cfg))
    return definitions


def type_names(node: Node):
    if node.type in {"type_identifier", "scoped_type_identifier"}:
        yield (node.child_by_field_name("name") or node).text.decode()
    else:
        for child in node.named_children:
            yield from type_names(child)


def inventory(definitions: dict[str, list[Definition]], roots=ROOTS) -> list[dict]:
    used = set()
    policy_hits = set()
    rows = []

    def definition(name):
        candidates = definitions.get(name, [])
        if len(candidates) != 1:
            raise ValueError(
                f"Expected one definition of {name}, found {len(candidates)}"
            )
        (entry,) = candidates
        if entry.node.has_error:
            raise ValueError(f"{entry.source}: Rust parse error in {name}")
        return entry

    def expand_types(name, seen=()):
        if name in NON_NAMESPACES or name in roots or name in seen:
            return
        candidates = [
            entry
            for entry in definitions.get(name, ())
            if entry.node.type in {"enum_item", "type_item"}
            or is_namespace_source(entry.source)
        ]
        if not candidates:
            return
        entry = definition(name)
        if entry.node.type == "enum_item":
            yield name, ()
            return
        if entry.node.type == "type_item":
            fields = [(entry.node.child_by_field_name("type"), ())]
        elif body := entry.node.child_by_field_name("body"):
            fields = cfg_items(body)
        else:
            return
        for field, attrs in fields:
            for inner in type_names(field):
                for target, cfg in expand_types(inner, (*seen, name)):
                    yield target, (*entry.cfg, *attrs, *cfg)

    def walk(name, prefix, inherited=(), parents=()):
        if name in parents:
            raise ValueError(f"{prefix}: recursive operation namespace {name}")
        used.add(name)
        entry = definition(name)
        body = entry.node.child_by_field_name("body")
        if entry.node.type != "enum_item":
            raise ValueError(f"{entry.source}: {name} is not an enum")
        for variant, attrs in cfg_items(body):
            if variant.type != "enum_variant":
                raise ValueError(f"{entry.source}: unexpected {variant.type} in {name}")
            variant_name = variant.child_by_field_name("name").text.decode()
            path = f"{prefix}.{variant_name}"
            children = list(
                dict.fromkeys(
                    child
                    for field in type_names(variant)
                    for child in expand_types(field)
                )
            )
            if len(children) > 1:
                raise ValueError(f"{path}: multiple operation selectors: {children}")
            cfg = (*inherited, *entry.cfg, *attrs)
            reason = None
            if children:
                ((child, edge_cfg),) = children
                kind = "wrapper"
                walk(child, path, (*cfg, *edge_cfg), (*parents, name))
            elif path in EXCLUDED:
                kind, reason = "excluded", EXCLUDED[path]
                policy_hits.add(path)
            elif path in DEFERRED_FORMS:
                kind, reason = "deferred-form", DEFERRED_FORMS[path]
                policy_hits.add(path)
            else:
                kind = "op"
                for ancestor, why in DEFERRED_OPS.items():
                    if path == ancestor or path.startswith(f"{ancestor}."):
                        kind, reason = "deferred-op", why
                        policy_hits.add(ancestor)
                        break
            rows.append(
                {
                    "path": path,
                    "kind": kind,
                    "source": f"{entry.source.as_posix()}::{name}",
                    "cfg": cfg,
                    "variant": " ".join(tokens(variant)),
                    **({"reason": reason} if reason else {}),
                }
            )

    for root in roots:
        walk(root, root)
    for name, entries in definitions.items():
        if name in used or name in NON_NAMESPACES:
            continue
        for entry in entries:
            if entry.node.type == "enum_item" and is_namespace_source(entry.source):
                raise ValueError(
                    f"Unaccounted enum {name} in expression source {entry.source}"
                )
    if roots == ROOTS:
        stale = (
            EXCLUDED.keys() | DEFERRED_FORMS.keys() | DEFERRED_OPS.keys()
        ) - policy_hits
        if stale:
            raise ValueError(f"Stale inventory policy: {', '.join(sorted(stale))}")
    rows.sort(key=lambda row: row["path"])
    if len({row["path"] for row in rows}) != len(rows):
        raise ValueError("Duplicate operation path; review cfg-dependent definitions")
    return rows


def detail_text(rows: list[dict]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def baseline(rows: list[dict]) -> dict:
    counts = defaultdict(Counter)
    for row in rows:
        root, form, *_ = row["path"].split(".")
        group = {"Agg": "agg", "Function": "function", "BinaryExpr": "operator"}.get(
            form, "expr-form"
        )
        counts[f"{root}.{group}"][row["kind"]] += 1
    return {
        "version": 1,
        "counts": {key: dict(value) for key, value in counts.items()},
        "detail_sha256": hashlib.sha256(detail_text(rows).encode()).hexdigest(),
    }


def historical_evidence(rows: list[dict]) -> tuple[dict, dict, dict]:
    data = json.loads((HERE / "c0_evidence.json").read_text())
    paths = {row["path"] for row in rows if row["kind"] == "op"}
    mappings = data["fixture_domains"]
    for path, ref in mappings.items():
        if path not in paths or not (HERE / ref["fixture"]).is_file():
            raise ValueError(f"Stale fixture evidence: {path}")
    historical = json.loads((HERE / data["historical_counts"]).read_text())["runs"]
    shadow = data["shadow_paths"]
    if len(set(shadow.values())) != len(shadow):
        raise ValueError(
            "Multiple T6 labels for the same DSL path; review count aggregation"
        )
    for path in shadow.values():
        if path not in mappings:
            raise ValueError(f"Unregistered shadow evidence: {path}")
    for lane, run in historical.items():
        if run["operations"].keys() != shadow.keys():
            raise ValueError(
                f"Shadow operation labels changed in {lane}; review path mapping"
            )
        if (
            sum(op.get("three-way", 0) for op in run["operations"].values())
            != run["counts"]["three-way"]
        ):
            raise ValueError(f"Shadow operation totals do not reconcile in {lane}")
    return mappings, shadow, historical


def report_detail(rows: list[dict], mappings: dict, shadow: dict) -> str:
    labels = {path: label for label, path in shadow.items()}
    return detail_text(
        [
            row
            if row["kind"] != "op"
            else {
                **row,
                "status": "partial-fixture" if row["path"] in mappings else "unknown",
                **(
                    {"fixture_domain": mappings[row["path"]]}
                    if row["path"] in mappings
                    else {}
                ),
                **(
                    {"historical_shadow_label": labels[row["path"]]}
                    if row["path"] in labels
                    else {}
                ),
            }
            for row in rows
        ]
    )


def evidence_summary(rows: list[dict], mappings: dict, historical: dict) -> None:
    for root in ROOTS:
        counts = Counter(
            row["kind"] for row in rows if row["path"].startswith(f"{root}.")
        )
        partial = sum(path.startswith(f"{root}.") for path in mappings)
        ordinary = counts.pop("op")
        total = ordinary + counts["deferred-op"]
        counts["unknown-op"] = ordinary - partial
        counts["partial-fixture-op"] = partial
        print(f"{root}: {total} operation paths; {dict(sorted(counts.items()))}")
    for lane, run in historical.items():
        agreements = sum(
            op.get("three-way", 0) > 0 for op in run["operations"].values()
        )
        print(
            f"T6 {lane}: {agreements} mapped DSL paths with three-way records, "
            f"{run['counts']['three-way']} three-way records"
        )


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__)
    output = args.add_mutually_exclusive_group()
    output.add_argument(
        "--baseline", action="store_true", help="print candidate counts and digest"
    )
    output.add_argument(
        "--detail", action="store_true", help="print source-backed detail as JSONL"
    )
    output.add_argument(
        "--observations", type=Path, help="join a current shadow JSONL or JSON summary"
    )
    options = args.parse_args()
    try:
        rows = inventory(read_definitions(ROOT))
        if options.baseline:
            print(json.dumps(baseline(rows), indent=2, sort_keys=True))
            return 0
        if options.observations:
            print(
                json.dumps(
                    observations(options.observations, rows), indent=2, sort_keys=True
                )
            )
            return 0
        mappings, shadow, historical = historical_evidence(rows)
        if options.detail:
            print(report_detail(rows, mappings, shadow), end="")
            return 0
        actual = baseline(rows)
        if json.loads(BASELINE.read_text()) != actual:
            print(
                "C0 source drift: review --detail and compare --baseline before updating.",
                file=sys.stderr,
            )
            print(json.dumps(actual, indent=2, sort_keys=True), file=sys.stderr)
            return 1
        evidence_summary(rows, mappings, historical)
    except (OSError, ValueError) as error:
        print(f"C0 inventory: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
