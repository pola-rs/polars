"""Compare Spark with the Spark Connect translator and the Polars SQL frontend.

Requires Java 21 and protoc. From the repository root:

    make build ARGS='--features polars-python/spark'
    uv pip install 'pyspark[connect]==4.3.0'
    .venv/bin/python tools/compare_spark.py
    .venv/bin/python tools/compare_spark.py --case remainder --plans

The exit code is nonzero if any case differs, fails or is unsupported.
"""

from __future__ import annotations

import argparse
import os
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from pyspark.errors import PySparkException
from pyspark.sql import SparkSession, functions as F

import polars as pl
from polars.convert._spark import from_pyspark
from polars.testing import assert_frame_equal


def write_orders(path):
    pl.DataFrame(
        {
            "country": ["a", "a", "a", "b", "b", None, "c"],
            "amount": [101, 100, 103, None, None, -5, 0],
            "small": [1, 2, 3, 4, None, -5, 0],
            "single": [1.5, 0.25, 2.0, None, None, 1.0, 0.25],
            "price": [1.5, 0.0, float("nan"), None, None, -1.5, 0.0],
        },
        schema_overrides={"small": pl.Int32, "single": pl.Float32},
    ).write_parquet(path)


def cases(df):
    amount, small, price = F.col("amount"), F.col("small"), F.col("price")
    key = F.col("country")
    yield (
        "filtered sum",
        df.filter(amount > 100).groupBy(key).agg(F.sum(amount).alias("total")),
        "SELECT country, SUM(amount) AS total FROM orders WHERE amount > 100 GROUP BY country",
    )
    yield (
        "null groups",
        df.groupBy(key).agg(
            F.sum(amount).alias("sum"),
            F.count(amount).alias("non_null"),
            F.count("*").alias("rows"),
            F.avg(amount).alias("avg"),
        ),
        "SELECT country, SUM(amount) AS `sum`, COUNT(amount) AS non_null, "
        "COUNT(*) AS `rows`, AVG(amount) AS `avg` FROM orders GROUP BY country",
    )
    yield (
        "empty aggregate",
        df.filter(amount > 1000).agg(
            F.sum(amount).alias("sum"), F.count("*").alias("rows")
        ),
        "SELECT SUM(amount) AS `sum`, COUNT(*) AS `rows` FROM orders WHERE amount > 1000",
    )
    yield (
        "integer sum",
        df.agg(F.sum(small).alias("total")),
        "SELECT SUM(small) AS total FROM orders",
    )
    yield (
        "float32 reductions",
        df.agg(F.sum("single"), F.avg("single")),
        "SELECT SUM(single) AS `sum(single)`, AVG(single) AS `avg(single)` FROM orders",
    )
    yield (
        "integer addition",
        df.select((small + 1).alias("value")),
        "SELECT small + 1 AS value FROM orders",
    )
    yield (
        "integer overflow",
        df.select((small + (2**31 - 1)).alias("value")),
        "SELECT small + 2147483647 AS value FROM orders",
    )
    yield (
        "mixed addition",
        df.select((small + amount).alias("value")),
        "SELECT small + amount AS value FROM orders",
    )
    yield (
        "negative remainder",
        df.select("amount", (amount % 3).alias("remainder")),
        "SELECT amount, amount % 3 AS remainder FROM orders",
    )
    yield (
        "division",
        df.select("amount", (amount / 2).alias("half")),
        "SELECT amount, amount / 2 AS half FROM orders",
    )
    yield (
        "division by zero",
        df.select("amount", (amount / small).alias("ratio")),
        "SELECT amount, amount / small AS ratio FROM orders",
    )
    yield (
        "three-valued logic",
        df.select(
            (amount.isNull() | (amount > 0)).alias("or"),
            (amount.isNotNull() & (amount > 0)).alias("and"),
            (~(amount == 100)).alias("not"),
        ),
        "SELECT amount IS NULL OR amount > 0 AS `or`, "
        "amount IS NOT NULL AND amount > 0 AS `and`, NOT (amount = 100) AS `not` FROM orders",
    )
    yield (
        "null-safe equality",
        df.select(amount.eqNullSafe(None).alias("is_null")),
        "SELECT amount <=> NULL AS is_null FROM orders",
    )
    yield (
        "NaN predicates",
        df.select(F.isnan(price).alias("is_nan"), (price > 1).alias("gt")),
        "SELECT ISNAN(price) AS is_nan, price > 1 AS gt FROM orders",
    )
    yield (
        "NaN min/max",
        df.agg(F.min(price).alias("min"), F.max(price).alias("max")),
        "SELECT MIN(price) AS `min`, MAX(price) AS `max` FROM orders",
    )
    yield (
        "literal broadcast",
        df.select(F.lit(1).alias("constant")),
        "SELECT 1 AS constant FROM orders",
    )
    yield (
        "range",
        df.sparkSession.range(8, -3, -2).filter(F.col("id") < 5),
        "SELECT id FROM range(8, -3, -2) AS r(id) WHERE id < 5",
    )


def spark_result(df):
    try:
        return pl.from_arrow(df.toArrow())
    except PySparkException as exc:
        return exc


def reference(df, sql):
    # Don't attribute a mistake in the paired SQL query to either Polars frontend.
    expected = spark_result(df)
    control = spark_result(df.sparkSession.sql(sql))
    if isinstance(expected, pl.DataFrame) and isinstance(control, pl.DataFrame):
        assert_frame_equal(expected, control, check_row_order=False, check_exact=True)
        return expected
    if (
        isinstance(expected, PySparkException)
        and isinstance(control, PySparkException)
        and expected.getCondition() is not None
        and expected.getCondition() == control.getCondition()
    ):
        return expected
    raise AssertionError(f"Spark DataFrame and SQL disagree: {expected} vs {control}")


def compare(expected, backend, build, plans):
    try:
        lf = build()
    except pl.exceptions.PolarsError as exc:
        return "plan error", exc
    try:
        if plans:
            print(f"{backend}:\n{lf.explain(optimized=False)}")
        actual = lf.collect()
    except (pl.exceptions.SQLInterfaceError, pl.exceptions.SQLSyntaxError) as exc:
        # SQL planning can be deferred until collect.
        return "SQL error", exc
    except pl.exceptions.PolarsError as exc:
        status = (
            "both errored" if isinstance(expected, PySparkException) else "Polars error"
        )
        return status, exc

    if isinstance(expected, PySparkException):
        return "Spark error", actual
    differences = []
    if expected.schema != actual.schema:
        differences.append("schema")
    try:
        assert_frame_equal(
            expected,
            actual,
            check_row_order=False,
            check_dtypes=False,
            check_exact=True,
        )
    except AssertionError:
        differences.append("values")
    return " + ".join(differences) or "match", actual


def run_case(df, sql, ctx, plans):
    if plans:
        print(f"Spark Connect:\n{df._plan.plan(df.sparkSession.client)}")
        print(f"SQL: {sql}")
    expected = reference(df, sql)
    results = {"Spark": expected}
    statuses = {}
    for backend, build in [
        ("Polars DSL", lambda: from_pyspark(df)),
        ("Polars SQL", lambda: ctx.execute(sql)),
    ]:
        status, results[backend] = compare(expected, backend, build, plans)
        statuses[backend] = status
    print("  " + " | ".join(f"{name}: {status}" for name, status in statuses.items()))
    if all(status == "match" for status in statuses.values()):
        return statuses
    for engine, result in results.items():
        if isinstance(result, Exception):
            message = str(result).partition("\n")[0]
            print(f"  {engine}: {type(result).__name__}: {message}")
        else:
            print(f"  {engine}: {result.schema} {result.rows()}")
    return statuses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", default="", help="only run case names containing TEXT"
    )
    parser.add_argument(
        "--plans", action="store_true", help="print SQL and logical plans"
    )
    parser.add_argument("--ansi", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    counts = defaultdict(Counter)
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    with TemporaryDirectory() as tmp:
        spark = (
            SparkSession.builder.remote("local[2]")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.ansi.enabled", str(args.ansi).lower())
            .config("spark.sql.shuffle.partitions", "2")
            .config("spark.sql.warehouse.dir", str(Path(tmp) / "warehouse"))
            .getOrCreate()
        )
        try:
            print(
                f"Spark {spark.version}, ANSI={spark.conf.get('spark.sql.ansi.enabled')}, Polars {pl.__version__}"
            )
            path = Path(tmp) / "orders.parquet"
            write_orders(path)
            orders = spark.read.parquet(str(path))
            orders.createOrReplaceTempView("orders")
            ctx = pl.SQLContext(orders=pl.scan_parquet(path))
            for name, df, sql in cases(orders):
                if args.case not in name:
                    continue
                print(name)
                for backend, status in run_case(df, sql, ctx, args.plans).items():
                    counts[backend][status] += 1
        finally:
            spark.stop()
    if not counts:
        parser.error("no matching case")
    for backend, outcomes in counts.items():
        print(f"{backend}: {dict(outcomes)}")
    return int(any(c["match"] != c.total() for c in counts.values()))


if __name__ == "__main__":
    raise SystemExit(main())
