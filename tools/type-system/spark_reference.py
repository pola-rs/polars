"""Capture Spark ANSI observations, compare languages or verify the Rust ANSI consumer."""

import argparse
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from numeric_matrix import CASES, OPERATORS, inputs, projection
from typing_checks import observe

SPARK_VERSION = "4.3.0"
SETTINGS = {
    "spark.sql.ansi.enabled": "true",
    "spark.sql.decimalOperations.allowPrecisionLoss": "true",
    "spark.sql.session.timeZone": "UTC",
}

# Reviewable subset of the Spark capture, not expectations for either Polars language.
EXAMPLES = {
    "mul_column_i16_i32": {"dtype": "Int32", "values": [-10, -21, 0, None, None, None]},
    "mul_column_d10s2_d20s6": {
        "dtype": str(pl.Decimal(31, 8)),
        "values": [
            Decimal("1.51851741"),
            Decimal("18.37500000"),
            Decimal(0),
            None,
            None,
            None,
        ],
    },
    "rem_column_i32_i32": {"dtype": "Int32", "values": [-1, 1, 0, None, None, None]},
    "add_scalar_i8_lit": {"dtype": "Int32", "values": [-3, 9, 2, 11, None, None]},
    "add_overflow_i64": {"dtype": "Int64", "error": "ARITHMETIC_OVERFLOW"},
    "div_zero_i32": {"dtype": "Float64", "error": "DIVIDE_BY_ZERO"},
}


def capture(frame: pl.DataFrame) -> dict:
    import pyspark
    from pyspark.errors import ArithmeticException
    from pyspark.sql import SparkSession, functions as F
    from pyspark.sql.pandas.types import to_arrow_schema

    if pyspark.__version__ != SPARK_VERSION:
        raise ValueError(f"expected PySpark {SPARK_VERSION}, got {pyspark.__version__}")
    spark = (
        SparkSession.builder.master("local[2]")
        .config("spark.ui.enabled", "false")
        .config(map=SETTINGS)
        .getOrCreate()
    )
    results = {}
    try:
        if spark.version != SPARK_VERSION or any(
            spark.conf.get(k) != v for k, v in SETTINGS.items()
        ):
            raise ValueError("unexpected Spark version or session settings")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "inputs.parquet"
            frame.write_parquet(path)
            df = spark.read.parquet(str(path))
            if pl.Schema(to_arrow_schema(df.schema)) != frame.schema:
                raise ValueError("Spark read different input types")
            if sorted(df.collect(), key=lambda r: r.row) != frame.rows():
                raise ValueError("Spark read different input values")
            for name, (op, left, right) in CASES.items():
                fn, _ = OPERATORS[op]
                a, b = (
                    F.col(x) if isinstance(x, str) else F.lit(x).cast("int")
                    for x in (left, right)
                )
                query = df.select("row", fn(a, b).alias("out"))
                # A runtime ANSI failure must not erase a successful analysis.
                dtype = pl.Schema(to_arrow_schema(query.schema))["out"]
                entry = results[name] = {"dtype": str(dtype)}
                try:
                    rows = sorted(query.collect(), key=lambda r: r.row)
                except ArithmeticException as exc:
                    if not exc.getCondition():
                        raise
                    entry["error"] = exc.getCondition()
                else:
                    if [r.row for r in rows] != frame["row"].to_list():
                        raise ValueError(f"{name}: missing or duplicate Spark rows")
                    entry["values"] = [r.out for r in rows]
    finally:
        spark.stop()
    return results


def validate(results: dict, frame: pl.DataFrame) -> None:
    if results.keys() != CASES.keys():
        raise ValueError(f"different case IDs: {sorted(results.keys() ^ CASES.keys())}")
    for name, entry in results.items():
        if name in EXAMPLES and entry != EXAMPLES[name]:
            raise ValueError(f"{name}: unexpected Spark observation: {entry}")
        if "error" in entry:
            if name not in EXAMPLES:
                raise ValueError(f"{name}: unexpected Spark error: {entry}")
        elif len(entry["values"]) != frame.height:
            raise ValueError(f"{name}: wrong number of Spark rows")


def compare(query: pl.LazyFrame, reference: dict) -> list[str]:
    schema, frame = observe(query)
    planned, result = schema["out"], frame["out"]
    differences = []
    if not planned.is_(result.dtype):
        differences.append("schema/execution")
    if str(planned) != reference["dtype"]:
        differences.append("dtype")
    if "error" in reference:
        differences.append(reference["error"])
    elif result.to_list() != reference["values"]:
        # Python compares int, Decimal and float without finding a common float dtype.
        differences.append("values")
    return differences


def verify_spark(query: pl.LazyFrame, reference: dict) -> str:
    planned = query.clone().collect_schema()["out"]
    if str(planned) != reference["dtype"]:
        raise AssertionError(f"planned {planned}, expected {reference['dtype']}")
    try:
        result = query.collect()["out"]
    except pl.exceptions.ComputeError as exc:
        condition = str(exc).splitlines()[0].partition(":")[0]
        if condition != reference.get("error"):
            raise
        return condition
    if "error" in reference:
        raise AssertionError(f"expected execution error {reference['error']}")
    if not planned.is_(result.dtype) or result.to_list() != reference["values"]:
        raise AssertionError(
            f"got {result.dtype} {result.to_list()}, expected {reference}"
        )
    return "match"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["capture", "replay", "verify"])
    parser.add_argument("path", type=Path)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    frame = inputs()
    metadata = {
        "spark": SPARK_VERSION,
        "settings": SETTINGS,
        "schema": str(frame.schema),
        "rows": repr(frame.rows()),
        "expressions": {name: list(case) for name, case in CASES.items()},
    }
    if args.action == "capture":
        if args.path.exists():
            raise FileExistsError(args.path)
        args.path.parent.mkdir(parents=True, exist_ok=True)
        results = capture(frame)
        validate(results, frame)
        with args.path.open("x") as f:
            json.dump(
                {"metadata": metadata, "cases": results},
                f,
                default=str,
                allow_nan=False,
            )
        print(f"Captured {len(results)} cases in {args.path}")
        return

    data = json.loads(args.path.read_text())
    if data["metadata"] != metadata:
        raise ValueError(
            "different Spark settings, inputs or expressions; regenerate the reference"
        )
    results = data["cases"]
    for entry in results.values():
        if entry["dtype"].startswith("Decimal") and "values" in entry:
            entry["values"] = [
                None if v is None else Decimal(v) for v in entry["values"]
            ]
    validate(results, frame)
    for personality in ("spark",) if args.action == "verify" else ("native", "sql"):
        counts = Counter()
        for name, case in CASES.items():
            query = frame.lazy().select(out=projection(case, personality))
            if personality == "spark":
                try:
                    status = verify_spark(query, results[name])
                except Exception as exc:
                    exc.add_note(name)
                    raise
            else:
                status = "+".join(compare(query, results[name])) or "match"
            counts[status] += 1
            if args.verbose:
                print(personality, name, status)
        print(personality, counts.total(), dict(counts))


if __name__ == "__main__":
    main()
