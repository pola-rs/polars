import json
import unittest

import c0_inventory as c0
import tree_sitter_rust
from tree_sitter import Language, Parser


def fixture(source):
    parser = Parser(Language(tree_sitter_rust.language()))
    tree = parser.parse(source.encode())
    assert not tree.root_node.has_error
    definitions = {}
    for item, cfg in c0.declarations(tree.root_node):
        name = item.child_by_field_name("name").text.decode()
        definitions[name] = [
            c0.Definition(c0.NAMESPACE_DIRS[0] / "fixture.rs", item, cfg)
        ]
    return definitions


class C0InventoryTest(unittest.TestCase):
    def test_checked_baseline(self):
        rows = c0.inventory(c0.read_definitions(c0.ROOT))
        self.assertEqual(json.loads(c0.BASELINE.read_text()), c0.baseline(rows))

    def test_domain_and_observer_evidence_are_distinct(self):
        rows = c0.inventory(c0.read_definitions(c0.ROOT))
        mappings, shadow, _ = c0.historical_evidence(rows)
        entries = map(json.loads, c0.report_detail(rows, mappings, shadow).splitlines())
        detail = {entry["path"]: entry for entry in entries}
        dot = detail["Expr.Function.ArrayExpr.Dot"]
        self.assertEqual(dot["status"], "partial-fixture")
        self.assertNotIn("historical_shadow_label", dot)
        self.assertEqual(
            detail["Expr.BinaryExpr.Plus"]["historical_shadow_label"], "add"
        )
        self.assertEqual(detail["AExpr.BinaryExpr.Plus"]["status"], "unknown")

    def test_variant_and_gate_changes_fail_drift(self):
        source = """
            enum Test { Function { function: Alias } }
            type Alias = Namespace;
            #[cfg(feature = "namespace")]
            enum Namespace {
                #[cfg(feature = "one")]
                One { args: Option<(u8, u32)> },
            }
        """
        variants = c0.inventory(fixture(source), ("Test",))
        wrapper, leaf = variants
        self.assertEqual(wrapper["kind"], "wrapper")
        self.assertEqual(leaf["path"], "Test.Function.One")
        self.assertEqual(len(leaf["cfg"]), 2)

        expected = c0.baseline(variants)
        added = c0.inventory(
            fixture(source.replace("One { args: Option<(u8, u32)> },", "One, Two,")),
            ("Test",),
        )
        self.assertNotEqual(c0.baseline(added)["counts"], expected["counts"])
        for old, new in (('"one"', '"renamed"'), ("u32", "u64"), ("One", "Other")):
            with self.subTest(new=new):
                actual = c0.baseline(
                    c0.inventory(fixture(source.replace(old, new)), ("Test",))
                )
                self.assertEqual(actual["counts"], expected["counts"])
                self.assertNotEqual(actual["detail_sha256"], expected["detail_sha256"])

    def test_namespace_cannot_become_one_leaf(self):
        source = """
            enum Test { Wrap(mod_new::New) }
            mod mod_new {
                #[cfg(feature = "new")]
                enum New { A, B }
            }
        """
        rows = c0.inventory(fixture(source), ("Test",))
        self.assertEqual(
            [(row["path"], row["kind"]) for row in rows],
            [("Test.Wrap", "wrapper"), ("Test.Wrap.A", "op"), ("Test.Wrap.B", "op")],
        )

    def test_unwired_namespace_is_not_ignored(self):
        with self.assertRaisesRegex(ValueError, "Unaccounted enum Future"):
            c0.inventory(fixture("enum Test { Leaf } enum Future { Leaf }"), ("Test",))

    def test_namespace_behind_binning_options_is_expanded(self):
        source = """
            enum Test { Bin(BinOptions) }
            struct BinOptions { method: Method, labels: Option<Vec<String>> }
            enum Method { Intervals { spec: Interval }, Quantiles }
            enum Interval { Breaks, Count(u32) }
        """
        rows = c0.inventory(fixture(source), ("Test",))
        self.assertEqual(
            {row["path"]: row["kind"] for row in rows},
            {
                "Test.Bin": "wrapper",
                "Test.Bin.Intervals": "wrapper",
                "Test.Bin.Intervals.Breaks": "op",
                "Test.Bin.Intervals.Count": "op",
                "Test.Bin.Quantiles": "op",
            },
        )
