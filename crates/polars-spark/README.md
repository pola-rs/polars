# Spark Connect plan translation

This experimental frontend translates a trusted Spark Connect `Relation` into a Polars `LazyFrame`.
Use `from_spark_relation` for decoded messages or `from_spark_plan` for uncompressed `Plan` bytes.
Neither entry point executes Spark or collects rows. A plan can read files accessible to the Polars
process.

The Python adapter uses private PySpark Connect APIs. It does not work with classic PySpark
DataFrames. For example, given a Connect session `spark`:

```python
from pyspark.sql import functions as F
from polars.convert._spark import from_pyspark

query = (
    spark.read.parquet("orders.parquet")
    .filter(F.col("amount") > 100)
    .groupBy(F.col("country"))
    .agg(F.sum("amount").alias("total"))
)
lf = from_pyspark(query)
print(lf.explain())
```

The translator accepts plain Parquet reads, ranges, filters, projections, limits and ordinary
grouped or global reductions. Use column expressions rather than SQL strings and explicitly alias
computed projections. Catalogs, cached inputs, joins, UDFs and session configuration are outside
this subset.

Scalar functions lower directly to Polars expressions, including SQL truncating remainder for `%`.
The supported subset includes math, strings, arrays, date and time operations (assuming a UTC Spark
session), and predicates. Use literal string slice lengths and padding characters. Arguments Spark
can skip, such as a `when` branch or a `coalesce` fallback, are restricted to columns, literals,
predicates and length checks. Unsupported operations raise an error. Type coercion, overflow,
division by zero and NaN handling can still differ from Spark.

## Build and test

Install `protoc` for the Apache Spark protobuf crate. From the repository root, with the development
environment set up:

```sh
make build ARGS='--features polars-python/spark'
uv pip install 'pyspark[connect]==4.3.0'
.venv/bin/pytest py-polars/tests/unit/interop/test_spark*.py
.venv/bin/python -m pytest tools/spark_compat
```

## Compatibility suite

The unit tests need no server. **Capture** needs Java 21 and PySpark to start one local Spark
Connect server. From the repository root, run:

```sh
.venv/bin/python -m tools.spark_compat capture
```

This downloads the
[Apache Spark 4.3.0 source archive](https://codeload.github.com/apache/spark/tar.gz/98bc0212c94705434471627068f41e374ccab143)
and checks the SHA-256 of the sorted fixture names and contents before using them. Pass
`--archive path/to/spark.tar.gz` to use a local copy. The cache defaults to `target/spark-compat`.
Capture never replaces an existing directory. To refresh, or to capture `--no-ansi`, choose a fresh
`--cache PATH`. Run one capture at a time: local Spark uses port 15002.

**Replay** needs only a Spark-enabled Polars build. It reads a trusted cache without modifying it,
starting a JVM, importing PySpark or downloading anything. The inputs have relative paths, so the
cache can be copied to another checkout.

```sh
.venv/bin/python -m tools.spark_compat run --report target/spark-baseline.json
.venv/bin/python -m tools.spark_compat run --family strings -v
.venv/bin/python -m tools.spark_compat run --case column_modulo
.venv/bin/python -m tools.spark_compat run --raw --report target/spark-raw.json
```

There are two distinct measurements:

- `--raw` wraps all
  [745 upstream relations](https://github.com/apache/spark/tree/98bc0212c94705434471627068f41e374ccab143/sql/connect/common/src/test/resources/query-tests/queries)
  in `Plan` messages. It only constructs a `LazyFrame`; it never resolves or executes the plans.
  Most use empty `LocalRelation` inputs. Translation alone does not establish correctness.
- Default replay compares execution against Spark. Capture substitutes small typed Parquet tables
  for schema-only local inputs, keeping plan IDs, and aliases computed outputs so generated names
  don't obscure operator behavior. It runs the **same normalized plan** on Spark and saves Arrow IPC
  results or the Spark error condition. `fixtures.py` limits execution to known deterministic
  operations and supported input shapes. Everything else has an explicit exclusion reason. The 17
  local edge cases from `tools/compare_spark.py` are included as family `edge`.

We compare column names and types separately from exact values, keeping duplicate rows but ignoring
order unless a range or global sort specifies it. Two exceptions aren't proof of parity:
`both_errored` still requires inspection. `--report` records each case, family, operator, status and
diagnostic. A strict run writes the report and **exits 1** for any in-scope non-pass.

### Iterating on a family

Save a full report before changing code. After rebuilding, run:

```sh
.venv/bin/python -m tools.spark_compat run --family math --baseline target/spark-baseline.json
.venv/bin/python -m tools.spark_compat run --baseline target/spark-baseline.json --report target/spark-after.json
```

Baseline mode accepts unchanged gaps, prints new passes and fails on a change to any non-pass status
(including unsupported → wrong values), a panic, or incompatible coverage. Keep the baseline and
cache fixed across workers. Each worker builds its own runtime, owns one family module under
`src/functions/` or `src/relations/`, and adds targeted Python tests. Register new scalar families
once in `src/functions/mod.rs`; only the matching family lowers arguments. Rerun the full comparison
after integration.

### Replay coverage

Spark 4.3.0, UTC, ANSI enabled. Raw translation accepted 2/745 (`range`, `read_parquet`). Execution
covered 367 adapted upstream queries and 17 local cases; 378 upstream cases were out of scope. These
are counts of **queries**, not percentages of the Spark API.

| Family     | In scope | Initial matches | Matched | Unsupported | Other differences |
| ---------- | -------: | --------------: | ------: | ----------: | ----------------: |
| Aggregate  |       45 |               7 |       7 |          37 |                 1 |
| Arrays     |       31 |               0 |      21 |          10 |                 0 |
| Binary     |       12 |               0 |       0 |          12 |                 0 |
| Math       |       72 |               4 |      43 |          29 |                 0 |
| Predicates |       28 |              15 |      25 |           3 |                 0 |
| Relations  |       47 |               8 |       8 |          39 |                 0 |
| Strings    |       80 |               0 |      39 |          41 |                 0 |
| Temporal   |       52 |               0 |      30 |          22 |                 0 |
| Edge       |       17 |              11 |      12 |           0 |                 5 |
| Total      |      384 |              45 |     185 |         193 |                 6 |

## Live three-way comparison

To investigate an edge case against Spark and the Polars SQL frontend without using a cache:

```sh
.venv/bin/python tools/compare_spark.py
.venv/bin/python tools/compare_spark.py --case 'filtered sum' --plans
.venv/bin/python tools/compare_spark.py --no-ansi
```

Each entry in `cases()` pairs a PySpark DataFrame with SQL text. The harness runs both on Spark
first and checks that they give the same schema and unordered rows, or the same Spark error code. It
then compares two independent Polars paths against the Spark DataFrame:

- **Polars DSL** translates the Connect plan directly with `from_pyspark`.
- **Polars SQL** runs the paired query through `SQLContext.execute`. The `orders` table in both SQL
  sessions reads the same Parquet file as the DataFrame.

Add a `(name, dataframe, sql)` entry to probe another operation. `--plans` prints the SQL, the
Connect relation and both Polars plans. `--no-ansi` changes the Spark reference only. The script
reports schema, value and planning or execution differences per frontend and exits nonzero on any
non-match.
