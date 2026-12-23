import json
import tempfile
import unittest
from pathlib import Path

from c0_inventory import ROOT, inventory, read_definitions
from c42_coverage import ROLLING_CALLBACK, missing_coverage

PLUS = "Expr.BinaryExpr.Plus"
EQ = "Expr.BinaryExpr.Eq"
COALESCE = "Expr.Function.Coalesce"
SUM = "Expr.Agg.Sum"
SQL = "Expr.Function.Sql.Binary.Plus"
EXTENSION = "Expr.Function.Extension.Storage"
THREE = {"records": 1, "typed": 1, "three-way": 1}


class C42CoverageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = inventory(read_definitions(ROOT))

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def artifact(self, name, data):
        path = self.directory / name
        path.write_text(json.dumps(data) + "\n", encoding="utf-8")
        return path

    def summary(self, name, counts):
        return self.artifact(name, {"source_paths": counts, "unattributed_records": 0})

    def test_scope_keeps_historic_baseline_and_excludes_callback(self):
        empty = self.summary("empty.json", {})
        data = missing_coverage(self.rows, [empty])
        self.assertEqual(data["historic_c0_dsl_operation_paths"], 456)
        self.assertEqual(data["source_union_dsl_operation_paths"], 460)
        self.assertEqual(data["in_scope"]["operation_paths"], 441)
        self.assertEqual(data["in_scope"]["missing_count"], 441)
        self.assertEqual(
            data["scope_delta"],
            {"sql_only": 16, "opaque_callbacks": 1, "extension_trust_gated": 2},
        )
        self.assertIn(ROLLING_CALLBACK, data["excluded"]["plugin_or_callback"])
        self.assertIn(EXTENSION, data["extension_trust_gated"])
        self.assertNotIn("Expr.Alias", data["excluded"]["plugin_or_callback"])
        self.assertIn("Expr.Over", data["in_scope"]["missing"])
        self.assertIn("Expr.UnionMatch", data["in_scope"]["missing"])
        self.assertIn("Expr.Function.UnionExpr.Tag", data["in_scope"]["missing"])

        updated = [
            {**row, "kind": "excluded", "reason": "opaque rolling callback"}
            if row["path"] == ROLLING_CALLBACK
            else row
            for row in self.rows
        ]
        reclassified = missing_coverage(updated, [empty])
        self.assertEqual(reclassified["historic_c0_dsl_operation_paths"], 456)
        self.assertEqual(reclassified["source_union_dsl_operation_paths"], 459)
        self.assertEqual(reclassified["in_scope"], data["in_scope"])

    def test_union_ignores_duplicate_witnesses_and_excluded_paths(self):
        left = self.summary(
            "left.json",
            {
                PLUS: THREE,
                EQ: {"records": 1, "typed": 1, "plan-only": 1},
                SUM: {"records": 1, "group-output-three-way": 1},
                SQL: THREE,
                EXTENSION: THREE,
                ROLLING_CALLBACK: THREE,
            },
        )
        right = self.summary(
            "right.json",
            {
                PLUS: THREE,
                COALESCE: THREE,
                EQ: {"records": 1, "typed": 1, "no-result": 1},
                "Expr.Cast": {"records": 1, "Invalid": 1, "no-plan": 1},
            },
        )
        data = missing_coverage(self.rows, [left, right])
        eligible = data["in_scope"]
        self.assertEqual(eligible["paths_with_three_way"], 2)
        self.assertEqual(eligible["missing_count"], 439)
        self.assertEqual(eligible["reported_without_three_way"], [SUM, EQ, "Expr.Cast"])
        statuses = eligible["missing_with_outcome"]
        self.assertEqual(statuses["plan-only"], [EQ])
        self.assertEqual(statuses["no-result"], [EQ])
        self.assertEqual(statuses["Invalid"], ["Expr.Cast"])
        self.assertEqual(statuses["group-output-three-way"], [SUM])
        self.assertEqual(
            data["lanes"][0]["in_scope_paths_with_group_output_three_way"], 1
        )

    def test_jsonl_ordinary_return_matches_aggregate_summary(self):
        detail = self.artifact(
            "detail.jsonl",
            {
                "records": [
                    {
                        "source_path": PLUS,
                        "source": "collect",
                        "phase": "returned",
                        "outcomes": ["typed", "three-way"],
                    },
                    {
                        "source_path": SUM,
                        "source": "collect",
                        "phase": "returned",
                        "comparison": "group_output",
                        "outcomes": ["group-output-three-way"],
                    },
                    {"operation": "eq", "outcomes": ["typed", "three-way"]},
                ]
            },
        )
        summary = self.summary(
            "summary.json",
            {
                PLUS: THREE,
                SUM: {"records": 1, "group-output-three-way": 1},
            },
        )
        actual = missing_coverage(self.rows, [detail])
        self.assertEqual(
            actual["in_scope"], missing_coverage(self.rows, [summary])["in_scope"]
        )
        self.assertEqual(actual["lanes"][0]["unattributed_records"], 1)
        self.assertEqual(actual["in_scope"]["paths_with_three_way"], 1)
        self.assertIn(SUM, actual["in_scope"]["missing"])

    def test_jsonl_rejects_mislabeled_nonstandalone_events(self):
        ordinary = {
            "source_path": PLUS,
            "source": "collect",
            "phase": "returned",
            "outcomes": ["typed", "three-way"],
        }
        for edit in (
            {"source": "schema"},
            {"phase": "planned"},
            {"comparison": "group_output"},
            {"outcomes": ["typed", "three-way", "Invalid"]},
        ):
            with self.subTest(edit=edit):
                artifact = self.artifact("bad.jsonl", {"records": [ordinary | edit]})
                with self.assertRaisesRegex(ValueError, "not a standalone three-way"):
                    missing_coverage(self.rows, [artifact])

    def test_summary_rejects_overlapping_output_counts_and_wrapper_ids(self):
        for counts, error in (
            ({PLUS: {**THREE, "group-output-three-way": 1}}, "overlapping standalone"),
            ({"Expr.Function.ListExpr": THREE}, "not an attributable C0 DSL"),
        ):
            artifact = self.summary("bad.json", counts)
            with self.assertRaisesRegex(ValueError, error):
                missing_coverage(self.rows, [artifact])

    def test_legacy_operation_names_are_not_paths(self):
        legacy = self.artifact(
            "legacy.json", {"operations": {"add": {"three-way": 100}}}
        )
        data = missing_coverage(self.rows, [legacy])
        self.assertEqual(data["in_scope"]["paths_with_three_way"], 0)
        self.assertIsNone(data["lanes"][0]["unattributed_records"])
