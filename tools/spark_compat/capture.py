"""Spark-dependent side of the compatibility harness."""

import json
import os
from collections import Counter
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyspark
from pyspark.errors import PySparkException
from pyspark.sql import SparkSession
from pyspark.sql.connect import proto

from tools.compare_spark import cases, reference, write_orders

from . import CACHE_VERSION, SPARK_REVISION, SPARK_VERSION
from .fixtures import normalize, queries, write_inputs


def save_reference(name, plan, result):
    Path(f"plans/{name}.bin").write_bytes(plan.SerializeToString())
    if isinstance(result, PySparkException):
        if not result.getCondition():
            raise result
        return {"error": result.getCondition()}
    with pa.ipc.new_file(f"results/{name}.arrow", result.schema) as writer:
        writer.write_table(result)
    return {}


def record(spark, upstream):
    for directory in ("raw", "plans", "results"):
        Path(directory).mkdir()
    write_inputs()
    entries = {}
    for name, root in upstream:
        Path(f"raw/{name}.bin").write_bytes(proto.Plan(root=root).SerializeToString())
        family, op, reason = normalize(root)
        entry = entries[name] = {"family": family, "op": op}
        if reason:
            entry["skip"] = reason
            continue
        if root.HasField("range") or (root.HasField("sort") and root.sort.is_global):
            entry["ordered"] = True
        plan = proto.Plan(root=root)
        try:
            table, _, _ = spark.client.to_table(plan, {})
        except PySparkException as exc:
            table = exc
        try:
            entry.update(save_reference(name, plan, table))
        except Exception as exc:
            exc.add_note(f"capturing {name}")
            raise

    # Keep the paired PySpark/SQL edge cases even if no upstream fixture exercises them.
    write_orders(Path("orders.parquet"))
    orders = spark.read.parquet("orders.parquet")
    orders.createOrReplaceTempView("orders")
    for label, df, sql in cases(orders):
        name = "edge_" + label.replace(" ", "_").replace("/", "_")
        result = reference(df, sql)
        if not isinstance(result, PySparkException):
            result = result.to_arrow()
        plan = proto.Plan(root=df._plan.plan(spark.client))
        entries[name] = {
            "family": "edge",
            "op": label,
            **save_reference(name, plan, result),
        }
    return entries


def generate(cache, archive, ansi):
    if cache.exists():
        raise SystemExit(f"{cache} exists; choose a fresh --cache directory")
    if pyspark.__version__ != SPARK_VERSION:
        raise SystemExit(f"expected PySpark {SPARK_VERSION}, got {pyspark.__version__}")
    upstream = list(queries(archive))
    print(
        f"Verified {len(upstream)} upstream relations at {SPARK_REVISION}", flush=True
    )
    cache.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    # Relative Parquet paths in the protobufs make the finished cache relocatable.
    with TemporaryDirectory(dir=cache.parent) as tmp:
        with chdir(tmp):
            spark = (
                SparkSession.builder.remote("local[2]")
                .config("spark.ui.enabled", "false")
                .config("spark.sql.session.timeZone", "UTC")
                .config("spark.sql.shuffle.partitions", "2")
                .config("spark.sql.ansi.enabled", str(ansi).lower())
                .getOrCreate()
            )
            try:
                if spark.version != SPARK_VERSION:
                    raise ValueError(
                        f"expected Spark {SPARK_VERSION}, got {spark.version}"
                    )
                if spark.conf.get("spark.sql.ansi.enabled") != str(ansi).lower():
                    raise ValueError("Spark did not apply the requested ANSI mode")
                entries = record(spark, upstream)
            finally:
                spark.stop()
            manifest = {
                "version": CACHE_VERSION,
                "spark": SPARK_VERSION,
                "revision": SPARK_REVISION,
                "ansi": ansi,
                "cases": entries,
            }
            Path("manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        Path(tmp).rename(cache)
    print(f"Saved {len(entries)} cases in {cache}")
    print(
        "Spark errors:", Counter(e["error"] for e in entries.values() if "error" in e)
    )
