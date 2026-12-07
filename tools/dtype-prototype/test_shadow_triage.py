import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from shadow_triage import disposition, report_records, signature, summarize


def finding(**overrides):
    return {
        "operation": "truediv",
        "source_path": "Expr.BinaryExpr.TrueDivide",
        "source": "collect",
        "engine": "streaming",
        "scope": "select",
        "root_count": 1,
        "parameters": {},
        "inputs": [{"float": "1.5"}, {"column": "f", "dtype": "Float32"}],
        "oracle": "Float32",
        "planned": "Float64",
        "actual": "Float32",
        "phase": "returned",
        "plan_matches": False,
        "actual_matches": True,
        "plan_actual_matches": False,
        "outcomes": ["typed", "plan-mismatch", "plan-actual-mismatch", "unexpected"],
    } | overrides


class ShadowTriageTest(unittest.TestCase):
    def test_aggregate_engines_and_gate_statuses_by_semantic_signature(self):
        first = finding(aliases=["original"], root_index=1)
        second = finding(
            operation="/",
            aliases=["renamed"],
            inputs=[
                {"float": "1.5"},
                {"column": "other", "dtype": "Float32", "aliases": ["label"]},
            ],
            engine="in-memory",
            exception="an existing registry entry",
            outcomes=["typed", "plan-mismatch", "plan-actual-mismatch", "known"],
        )
        report = summarize([("test_longer_case", first), ("test_a", second)])
        self.assertEqual(report["record_count"], 2)
        self.assertEqual(report["signature_count"], 1)
        self.assertEqual(report["categories"], {"engine-result-divergence": 2})
        (group,) = report["groups"]
        self.assertEqual(group["example_nodeid"], "test_a")
        self.assertEqual(group["engines"], {"in-memory": 1, "streaming": 1})
        self.assertEqual(group["statuses"], {"known": 1, "unexpected": 1})

    def test_signature_preserves_types_literal_text_order_and_boundary(self):
        base = finding()
        alternatives = [
            {"source_path": "Expr.BinaryExpr.Plus"},
            {"inputs": [{"float": "1.5000000000000002"}, base["inputs"][1]]},
            {"inputs": [{"typed": "Float64"}, base["inputs"][1]]},
            {"inputs": [{"series": "Float64"}, base["inputs"][1]]},
            {"inputs": list(reversed(base["inputs"]))},
            {"parameters": {"window": 2}},
            {"scope": "group_by"},
            {"input_steps": ["HStack"]},
            {"error": "ComputeError"},
            {"phase": "planned"},
            {"oracle": None},
            {"planned": "Float32"},
            {"actual": "Float64"},
            {"plan_actual_matches": None},
        ]
        for change in alternatives:
            with self.subTest(change=change):
                self.assertNotEqual(signature(base), signature(base | change))

    def test_nested_operands_keep_logical_names_and_same_column_provenance(self):
        first = {
            "operation": "struct.field_by_name(tag)",
            "source_path": "Expr.Function.StructExpr.FieldByName",
            "parameters": {"field": "tag"},
            "inputs": [
                {"column": "x", "dtype": {"Struct": [["tag", {"Enum": ["b", "a"]}]]}}
            ],
        }
        a = finding(inputs=[first, {"column": "x", "dtype": "Float32"}])
        b = finding(
            inputs=[
                first
                | {
                    "operation": "other display",
                    "inputs": [
                        {
                            "column": "renamed",
                            "dtype": {"Struct": [["tag", {"Enum": ["b", "a"]}]]},
                        }
                    ],
                },
                {"column": "renamed", "dtype": "Float32"},
            ]
        )
        self.assertEqual(signature(a), signature(b))
        distinct = finding(
            inputs=[first, {"column": "independent", "dtype": "Float32"}]
        )
        self.assertNotEqual(signature(a), signature(distinct))
        other_metadata = first | {
            "inputs": [
                {"column": "x", "dtype": {"Struct": [["tag", {"Enum": ["a", "b"]}]]}}
            ]
        }
        self.assertNotEqual(
            signature(a), signature(a | {"inputs": [other_metadata, a["inputs"][1]]})
        )

    def test_missing_path_never_borrows_display_identity(self):
        unattributed = finding(source_path=None, operation="Expr.BinaryExpr.TrueDivide")
        self.assertIsNone(signature(unattributed)["source_path"])
        self.assertNotEqual(signature(unattributed), signature(finding()))

    def test_disposition_distinguishes_evidence_not_dtype_strings(self):
        rejected = finding(
            diagnostic_kind="Invalid",
            oracle=None,
            actual=None,
            plan_actual_matches=None,
            phase="planned",
            error="SchemaMismatch",
        )
        cases = [
            (finding(), [], "engine-result-divergence"),
            (finding(), ["observer-error"], "observer-defect"),
            (rejected, [], "late-static-rejection"),
            (rejected | {"root_count": 2}, [], "rejected-with-field"),
            (rejected | {"error": "IO"}, [], "rejected-with-field"),
            (rejected | {"source": "schema", "error": None}, [], "rejected-plan-only"),
            (
                rejected | {"planned": None, "phase": "planning"},
                [],
                "rejected-without-field",
            ),
            (
                rejected | {"actual": "Float64", "phase": "returned"},
                [],
                "rejected-but-returned",
            ),
            (
                finding(plan_actual_matches=None, actual_matches=False),
                [],
                "oracle-result-disagreement",
            ),
            (finding(plan_actual_matches=None), [], "oracle-plan-disagreement"),
            (
                finding(plan_actual_matches=None, source="schema"),
                [],
                "oracle-plan-only-disagreement",
            ),
            (
                finding(plan_actual_matches=None, plan_matches=None, source="schema"),
                [],
                "plan-only",
            ),
        ]
        for record, flags, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(disposition(record, flags), expected)

    def test_status_filter_and_limit_do_not_change_full_counts(self):
        rows = [
            ("test_a", finding()),
            ("test_b", finding(parameters={"rank": 3})),
            ("test_c", finding(outcomes=["known"])),
            ("test_d", finding(outcomes=["typed", "three-way"])),
        ]
        report = summarize(rows, statuses=["unexpected"], limit=1)
        self.assertEqual(report["record_count"], 2)
        self.assertEqual(report["signature_count"], 2)
        self.assertEqual(report["omitted_signatures"], 1)
        self.assertEqual(len(report["groups"]), 1)
        self.assertEqual(
            report, summarize(reversed(rows), statuses=["unexpected"], limit=1)
        )
        self.assertEqual(summarize(rows)["record_count"], 3)
        self.assertEqual(summarize(rows, all_records=True)["record_count"], 4)

    def test_summary_and_companion_records(self):
        record = finding()
        clean = finding(outcomes=["typed", "three-way"], plan_actual_matches=True)
        with tempfile.TemporaryDirectory() as directory:
            summary = Path(directory) / "report.json"
            summary.write_text(
                json.dumps({"findings": [record | {"nodeid": "test_a"}]}),
                encoding="utf-8",
            )
            detail = Path(directory) / "report.json.jsonl"
            detail.write_text(
                json.dumps({"nodeid": "test_a", "records": [record, clean]}) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(
                summarize(report_records(summary)), summarize(report_records(detail))
            )
            with self.assertRaisesRegex(ValueError, "requires per-test"):
                list(report_records(summary, all_records=True))

    def test_cli_writes_local_summary_and_does_not_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "report.json"
            report.write_text(
                json.dumps({"findings": [finding(nodeid="test_a")]}),
                encoding="utf-8",
            )
            command = [
                sys.executable,
                str(Path(__file__).with_name("shadow_triage.py")),
                str(report),
            ]
            text = subprocess.run(
                command, check=True, capture_output=True, text=True
            ).stdout
            self.assertIn("1 records across 1 signatures", text)
            self.assertIn("engine-result-divergence", text)
            self.assertIn("example=test_a", text)
            data = subprocess.run(
                [*command, "--format", "json", "--limit", "0"],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(json.loads(data.stdout)["signature_count"], 1)

    def test_malformed_detail_reports_line(self):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "report.jsonl"
            report.write_text('{"records":[]}\n{"records":{}}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"report.jsonl:2:"):
                list(report_records(report))
