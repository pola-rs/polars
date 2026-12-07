import json
import tempfile
import unittest
from pathlib import Path

import c0_inventory as c0
from c11_observations import observations

FIELD = "Expr.Function.StructExpr.FieldByName"
PLUS = "Expr.BinaryExpr.Plus"


class C11ObservationsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = c0.inventory(c0.read_definitions(c0.ROOT))

    def report(self, suffix, text):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / f"report{suffix}"
            path.write_text(text, encoding="utf-8")
            return observations(path, self.rows)

    def per_test(self, *records):
        return self.report(
            ".jsonl",
            json.dumps({"nodeid": "test_queries", "records": records}) + "\n",
        )

    def test_explicit_identity_groups_aliases_and_display_labels(self):
        report = self.per_test(
            {
                "source_path": FIELD,
                "operation": "struct.field_by_name(a)",
                "aliases": ["a_alias"],
                "outcomes": ["typed", "three-way"],
            },
            {
                "source_path": FIELD,
                "operation": "struct.field_by_name(b)",
                "aliases": ["b_alias"],
                "outcomes": ["typed", "plan-only"],
            },
            {"source_path": FIELD, "outcomes": ["Invalid", "no-plan"]},
            {"source_path": PLUS, "outcomes": ["Unsupported", "plan-only"]},
            {"operation": "add", "outcomes": ["typed", "three-way"]},
            {
                "source_path": None,
                "operation": "cov",
                "outcomes": ["typed", "three-way"],
            },
        )
        self.assertEqual(report["paths_seen"], 2)
        self.assertEqual(report["paths_with_three_way"], 1)
        self.assertEqual(report["unattributed_records"], 2)
        self.assertEqual(report["attributed_records"], 4)
        self.assertEqual(
            report["source_paths"][FIELD],
            {
                "records": 3,
                "typed": 2,
                "three-way": 1,
                "plan-only": 1,
                "Invalid": 1,
                "no-plan": 1,
            },
        )
        self.assertEqual(
            report["source_paths"][PLUS],
            {"records": 1, "Unsupported": 1, "plan-only": 1},
        )

    def test_rejects_explicit_non_leaves_and_non_dsl_paths(self):
        for path in (
            "Expr.Function.ListExpr",
            "Expr.Function.ListExpr.SetOperation",
            "Expr.Function.Sql.Binary.Eq",
            "Expr.Function.StructExpr.MapFieldNames",
            "Expr.Function.StringExpr.DoesNotExist",
            "AExpr.BinaryExpr.Plus",
        ):
            with (
                self.subTest(path=path),
                self.assertRaisesRegex(
                    ValueError, "line 1: .* not an attributable C0 DSL operation leaf"
                ),
            ):
                self.per_test({"source_path": path, "outcomes": ["typed", "three-way"]})

    def test_current_summary_uses_paths_not_operation_labels(self):
        report = self.report(
            ".json",
            json.dumps(
                {
                    "source_paths": {
                        PLUS: {
                            "records": 3,
                            "typed": 2,
                            "three-way": 1,
                            "Unsupported": 1,
                        },
                        FIELD: {"records": 1, "typed": 1, "plan-only": 1},
                    },
                    "unattributed_records": 5,
                    "operations": {"legacy": {"typed": 1000, "three-way": 1000}},
                }
            ),
        )
        self.assertEqual(report["paths_seen"], 2)
        self.assertEqual(report["paths_with_three_way"], 1)
        self.assertEqual(report["attributed_records"], 4)
        self.assertEqual(report["unattributed_records"], 5)

    def test_legacy_summary_has_no_attributable_records(self):
        report = self.report(
            ".json",
            json.dumps(
                {
                    "operations": {"add": {"typed": 10, "three-way": 10}},
                    "findings": [{"source_path": PLUS}],
                }
            ),
        )
        self.assertEqual(report["source_paths"], {})
        self.assertEqual(report["paths_with_three_way"], 0)
        self.assertIsNone(report["unattributed_records"])

    def test_rejects_inconsistent_three_way_claims(self):
        with self.assertRaisesRegex(ValueError, "inconsistent three-way"):
            self.per_test(
                {"source_path": PLUS, "outcomes": ["typed", "three-way", "plan-only"]}
            )
        with self.assertRaisesRegex(ValueError, "inconsistent three-way"):
            self.report(
                ".json",
                json.dumps(
                    {
                        "source_paths": {
                            PLUS: {
                                "records": 2,
                                "typed": 2,
                                "three-way": 2,
                                "plan-only": 1,
                            }
                        },
                        "unattributed_records": 0,
                    }
                ),
            )
