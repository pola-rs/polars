import json
import tempfile
import unittest
from pathlib import Path

from c0_inventory import ROOT
from d35_constructor_coverage import (
    COUNT,
    EXCLUDED,
    MASKS,
    NULL_COUNT,
    PATHS,
    SHIFT,
    admitted_constructors,
    constructor,
    read_lane,
    witness_key,
)

ADMITTED = {"Int16": False, "String": False, "List": True, "Enum": True}
IS_NULL = "Expr.Function.Boolean.IsNull"
REVERSE = "Expr.Function.Reverse"


def event(path, dtype, *, engine="streaming", offset="1", **changes):
    out = (
        "UInt32"
        if path in (COUNT, NULL_COUNT)
        else "Boolean"
        if path in MASKS
        else dtype
    )
    inputs = [{"column": "x", "dtype": dtype}]
    if path == SHIFT:
        inputs.append({"int": offset})
    return {
        "source_path": path,
        "scope": "select",
        "engine": engine,
        "source": "collect",
        "phase": "returned",
        "parameters": {},
        "output": "out",
        "query": 1,
        "root_index": 0,
        "inputs": inputs,
        "oracle": out,
        "planned": out,
        "actual": out,
        "plan_matches": True,
        "actual_matches": True,
        "plan_actual_matches": True,
        "outcomes": ["typed", "three-way"],
    } | changes


class ConstructorCoverageTests(unittest.TestCase):
    def test_source_constructors_and_native_tags(self):
        admitted = admitted_constructors(ROOT)
        self.assertEqual(len(admitted), 29)
        self.assertFalse(admitted.keys() & EXCLUDED.keys())
        self.assertEqual(constructor("List(Int16)", admitted), "List")
        self.assertEqual(constructor({"List": "BinaryOffset"}, admitted), "List")
        self.assertEqual(constructor({"Enum": ["b", "a"]}, admitted), "Enum")
        for dtype in ("Unknown", "List(Object)", {"Int16": []}, {}, {"New": [1]}):
            with self.subTest(dtype=dtype):
                self.assertIsNone(constructor(dtype, admitted))

    def test_no_credit_for_other_scopes_origins_or_engines(self):
        for change in (
            {"source_path": None},
            {"inputs": [{"typed": "Int16"}]},
            {"inputs": [{"column": "x", "dtype": "Int16", "aliases": ["a"]}]},
            {"expansion_index": 0},
            {"input_steps": ["Select"]},
            {"scope": "with_columns"},
            {"comparison": "group_output"},
            {"engine": "in-memory"},
            {"source": "schema"},
            {"phase": "planned"},
            {"outcomes": ["typed", "three-way", "known"]},
            {"outcomes": ["typed", "three-way", "Unsupported"]},
            {"outcomes": ["typed", "group-output-three-way"]},
            {"diagnostic_kind": "Unsupported"},
            {"actual_matches": False},
            {"plan_actual_matches": None},
            {"oracle": "Int16", "planned": "Int16", "actual": "Int16"},
        ):
            with self.subTest(change=change):
                r = event(IS_NULL, "Int16", **change)
                self.assertIsNone(witness_key(r, "streaming", ADMITTED))
        r = event(REVERSE, {"Enum": ["b", "a"]}, actual={"Enum": ["a", "b"]})
        self.assertIsNone(witness_key(r, "streaming", ADMITTED))
        r = event(
            SHIFT,
            "Int16",
            inputs=[{"column": "x", "dtype": "Int16"}, {"typed": "Int16"}],
        )
        self.assertIsNone(witness_key(r, "streaming", ADMITTED))

    def write_lane(self, folder, name, engine, records):
        summary = Path(folder) / f"{name}.json"
        summary.write_text(
            json.dumps(
                {
                    "affinity": engine,
                    "report_only": False,
                    "counts": {},
                    "coverage_errors": [],
                }
            ),
            encoding="utf-8",
        )
        Path(f"{summary}.jsonl").write_text(
            json.dumps({"nodeid": "test_projection[param]", "records": records}) + "\n",
            encoding="utf-8",
        )
        return summary

    def test_missing_constructor_and_shift_sign_are_local_to_each_lane(self):
        admitted = {"Int16": False, "String": False}
        with tempfile.TemporaryDirectory() as folder:
            reports = {}
            for engine in ("streaming", "in-memory"):
                records = [
                    event(path, dtype, engine=engine, offset=n, parameters=params)
                    for path in sorted(PATHS)
                    for dtype in admitted
                    for n in (("1", "-1") if path == SHIFT else ("1",))
                    for params in (
                        [{"include_nulls": True}, {"include_nulls": False}]
                        if path == COUNT
                        else [{}]
                    )
                ]
                if engine == "streaming":
                    records = [
                        r
                        for r in records
                        if r != event(IS_NULL, "String")
                        and r != event(SHIFT, "String", offset="-1")
                        and r
                        != event(COUNT, "String", parameters={"include_nulls": True})
                    ]
                    records.extend([event(IS_NULL, "Int16")] * 40)
                reports[engine] = self.write_lane(folder, engine, engine, records)

            full = read_lane(reports["in-memory"], "in-memory", admitted)
            partial = read_lane(reports["streaming"], "streaming", admitted)
            self.assertEqual(full["missing"], [])
            self.assertEqual(full["witnessed_cells"], 14)
            self.assertEqual(partial["witnessed_cells"], 11)
            self.assertEqual(
                partial["missing"],
                [
                    {
                        "path": COUNT,
                        "constructor": "String",
                        "parameters": {"include_nulls": True},
                    },
                    {"path": IS_NULL, "constructor": "String"},
                    {"path": SHIFT, "constructor": "String", "missing_offsets": ["-1"]},
                ],
            )
            with self.assertRaisesRegex(ValueError, "expected a streaming summary"):
                read_lane(reports["in-memory"], "streaming", admitted)

    def test_count_requires_an_original_boolean_parameter_and_rt32_result(self):
        for r in (
            event(COUNT, "Int16"),
            event(COUNT, "Int16", parameters={"include_nulls": 1}),
            event(COUNT, "Int16", parameters={"include_nulls": True, "other": 1}),
            event(NULL_COUNT, "Int16", actual="UInt64"),
            event("Expr.Len", "Int16"),
        ):
            with self.subTest(record=r):
                self.assertIsNone(witness_key(r, "streaming", ADMITTED))

    def test_summary_without_jsonl_is_not_observation_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            summary = self.write_lane(folder, "streaming", "streaming", [])
            Path(f"{summary}.jsonl").unlink()
            with self.assertRaises(FileNotFoundError):
                read_lane(summary, "streaming", ADMITTED)

    def test_strict_summary_with_coverage_errors_is_not_passing(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.write_lane(folder, "streaming", "streaming", [])
            summary = json.loads(path.read_text())
            summary["coverage_errors"] = ["no comparisons"]
            path.write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError, "passing strict lane"):
                read_lane(path, "streaming", ADMITTED)
