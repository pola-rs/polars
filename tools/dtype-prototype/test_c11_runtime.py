"""Focused test for a joined dtype-shadow runtime; no pytest plugin needed."""

import json
import unittest

import polars as pl
import polars._plr as plr


class C11RuntimeTest(unittest.TestCase):
    def test_original_aliases_display_labels_and_sql(self):
        field_a = pl.col("s").struct.field("a")
        field_b = pl.col("s").struct.field("b")
        self.assertNotEqual(str(field_a), str(field_b))
        query = (
            pl.DataFrame({"n": [1], "s": [{"a": 2, "b": "x"}]})
            .lazy()
            .select(
                field_a.alias("a1").alias("a2"),
                field_b.alias("b"),
                (pl.col("n") + pl.col("n")).alias("sum"),
                pl.sql_expr("n = 1").alias("eq"),
                pl.sql_expr("n / 2").alias("sql_div"),
            )
        )
        plr._dtype_shadow_start()
        try:
            result = query.collect_schema()
        finally:
            raw = json.loads(plr._dtype_shadow_finish())
        self.assertEqual(list(result), ["a2", "b", "sum", "eq", "sql_div"])
        paths = {
            entry["root_index"]: entry["source_path"] for entry in raw["schema_records"]
        }
        self.assertEqual(paths[0], "Expr.Function.StructExpr.FieldByName")
        self.assertEqual(paths[1], paths[0])
        self.assertEqual(paths[2], "Expr.BinaryExpr.Plus")
        # SQL equality already is a DSL operator; SQL division is still a SqlFunction.
        self.assertEqual(paths[3], "Expr.BinaryExpr.Eq")
        self.assertIsNone(paths.get(4))
