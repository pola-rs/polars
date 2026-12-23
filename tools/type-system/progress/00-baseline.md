# 0. Examples to preserve

**Question:** which differences must a shared resolver be able to describe without accidentally
changing the language? These are observations, not approved changes to native promotion rules.

Initial local probes used the Spark-enabled Polars 2.2.0 `rt32` development build in the
`dancsi/spark-connect` checkout at `922e41d51a`, with the uncommitted Spark translation, comparison
and sum changes present. No new type system was built. The earlier
[prototype](https://github.com/pola-rs/polars/tree/028166c048c0b2d7096beb96551b15334801bd74/tools/dtype-prototype)
was inspected separately, not merged.

The following probes gave the same observations with `POLARS_ENGINE_AFFINITY=streaming` and
`POLARS_ENGINE_AFFINITY=in-memory`. Run from the repository root with the checkout's own build:

```sh
.venv/bin/python - <<'PY'
from decimal import Decimal

import polars as pl

print(pl.__version__, pl.get_index_type(), pl._plr.__file__)
lf = pl.LazyFrame(
    {
        "i": [-5],
        "x": [1],
        "f": [3.0],
        "p": [True],
        "a": [Decimal("1.20")],
        "b": [Decimal("1.234567")],
    },
    schema_overrides={
        "i": pl.Int32,
        "x": pl.UInt8,
        "f": pl.Float32,
        "a": pl.Decimal(10, 2),
        "b": pl.Decimal(20, 6),
    },
)
i, f = pl.col("i"), pl.col("f")
case = "CASE WHEN p THEN 1.20 ELSE 2.30 END"
q = lf.with_columns(d=pl.sql_expr(case)).select(
    native=pl.col("a") * pl.col("b"),
    sql=pl.sql_expr("a * b"),
    remainder=pl.sql_expr("i % 3"),
    modulus=i % 3,
    mixed=pl.sql_expr("i % 3") + (i % 3),
    weak=1 / f,
    typed=pl.lit(1, dtype=pl.Int32) / f,
    widened=(1 / f).cast(pl.Float64),
    inline=pl.sql_expr(f"f + ({case})"),
    column=pl.sql_expr("f + d"),
    native_inline=f + pl.sql_expr(case),
)
print(q.collect_schema(), q.explain(), q.collect().row(0, named=True), sep="\n")
fold = lf.select(pl.col("x") + (pl.lit(300) + pl.lit(-1)))
print(fold.collect_schema())
for simplify in (False, True):
    opts = pl.QueryOptFlags(simplify_expression=simplify)
    print(simplify, fold.collect(optimizations=opts).schema)

u = pl.col("u")
hi = 2**63 - 1
arms = pl.LazyFrame({"u": [0, 1, 2]}, schema={"u": pl.UInt32}).select(
    first=pl.when(u == 0).then(-1).when(u == 1).then(hi).otherwise(u),
    second=pl.when(u == 1).then(hi).when(u == 0).then(-1).otherwise(u),
)
print(arms.collect_schema(), arms.collect().to_dict(as_series=False))
PY
```

| Probe                                   | Observed                                                                                |
| --------------------------------------- | --------------------------------------------------------------------------------------- |
| Native and SQL multiplication           | `Decimal(38,6)` with `1.481480` versus `Decimal(38,8)` with `1.48148040`.               |
| SQL remainder plus native modulus       | `-2 + 1 = -1`; both operands are `Int32`.                                               |
| Typed numerator versus widened quotient | Both outputs are `Float64`, but `0.3333333333333333` differs from `0.3333333432674408`. |
| Inline SQL `CASE`                       | SQL addition yields `Float32`; using the column or native addition yields `Float64`.    |
| Weak-only addition inside `x + ...`     | Schema and unsimplified execution give `Int16`; simplified execution gives `UInt16`.    |
| Mutually exclusive `when` arms          | Same values, but `first` yields `Int128` and `second` yields `Int64`.                   |

## Focused suite

First run on the same Spark checkout and existing development build above (CPython 3.14.11,
`polars-python/spark` enabled). Only `tools/type-system/` is needed on the new branch. The tests
don't import the Spark frontend, prototype or upstream test suite.

```sh
for engine in streaming in-memory; do
  POLARS_ENGINE_AFFINITY=$engine POLARS_TIMEOUT_MS=60000 .venv/bin/pytest -q tools/type-system
done
```

The [checks](../typing_checks.py) compare `collect_schema()` on a clone, the returned schema and
exact Python rows. A separate `planned=` expectation records a known discrepancy, not permission to
accept either dtype. Use ordinary `collect()` with the selected affinity, not `post_opt_callback`:
the latter routes through GPU-oriented optimization and an in-memory executor. No observation of the
optimized field of the actual collect yet.

- [Arithmetic](../tests/test_arithmetic.py): concrete multiplication, mixed SQL/native operations,
  invalid division and integer overflow. The SQL controls cover all four entry points. With `1.23`
  instead of `1.20`, the two multiplication results are `1.518517` and `1.51851741`.
- [Literals](../tests/test_literals.py) and [conditionals](../tests/test_conditionals.py): the
  remaining examples above, plus minimized T4, C33, C48, D40 and D28 cases. `1.5 / f` plans as
  `Float64` and returns `Float32`. `lit(2**31 - 1) + lit(1)` plans as `Int32`; with simplification
  off it wraps to `-2147483648`, and with it on returns `Int64(2147483648)`. Other flags use their
  defaults. [LIT-001](../decisions/LIT-001.md) remains open.
- [Matrix](../tests/test_matrix.py): 648 schema/execution checks (324 inputs per language), not 648
  independent semantic expectations. The [shared cases](../numeric_matrix.py) cover five operators
  on all ordered pairs of eight types, two typed scalar orientations, overflow and division by zero.
  Each input table has distinct left/right columns and all four null combinations.

Negative controls: requiring one schema for the folded `300 + -1` child failed separately in
planning or collection depending on the chosen expectation. Substituting `1/3` for the widened
quotient failed only on values. Dropping `div_column_f32_i64` from a capture failed replay by ID.
The suite also checks that `2**53 + 1` is not compared via a common float dtype.

## Spark ANSI reference

Only capture requires PySpark 4.3.0, Java 21 and PyArrow. Use a fresh output path. In a sandbox set
`JAVA_TOOL_OPTIONS="-Djava.io.tmpdir=$TMPDIR"` if Java's default temp directory is not writable.

```sh
ref=target/type-system-spark-4.3.0-ansi.json
SPARK_LOCAL_IP=127.0.0.1 .venv/bin/python tools/type-system/spark_reference.py capture "$ref"
for engine in streaming in-memory; do
  POLARS_ENGINE_AFFINITY=$engine .venv/bin/python tools/type-system/spark_reference.py replay "$ref"
done
```

The [capture](../spark_reference.py) verifies Spark's input types and values, reads each analyzed
dtype **before** execution and orders results by input row ID. Six small references live in
`EXAMPLES`; the rest stay outside version control. Replay checks the settings, inputs and case set.
Use `--verbose` for case IDs. These are language differences, not a Spark implementation pass rate.

| Compared with Spark 4.3 ANSI | Match | Dtype only | Values only | Both | Spark execution error |
| ---------------------------- | ----: | ---------: | ----------: | ---: | --------------------: |
| Native                       |   167 |         87 |          36 |   32 |                     2 |
| SQL                          |   203 |        107 |           0 |   12 |                     2 |

Both engines agreed. The decimal example has Spark type `Decimal(31,8)` and SQL's value.
`add_overflow_i64` and `div_zero_i32` still have analyzed types `Int64` and `Float64` despite
`ARITHMETIC_OVERFLOW` and `DIVIDE_BY_ZERO` at execution.

## Validation and handoff

Per engine: **682 focused tests passed** (under one second of pytest time here), plus **57 upstream
tests** in these families:

```sh
for engine in streaming in-memory; do
  POLARS_ENGINE_AFFINITY=$engine POLARS_TIMEOUT_MS=60000 PYTEST_XDIST_AUTO_NUM_WORKERS=2 \
    .venv/bin/pytest -q -n auto \
    py-polars/tests/unit/operations/arithmetic/test_arithmetic.py::test_literal_lhs_arithmetic_schema \
    py-polars/tests/unit/operations/arithmetic/test_arithmetic.py::test_truediv_int_literal_float_schema \
    py-polars/tests/unit/datatypes/test_datatypes.py::test_dyn_int_float_abs_adapts_to_float32_28539 \
    py-polars/tests/unit/sql/test_numeric.py::test_decimal_mul_div_result_scale \
    py-polars/tests/unit/sql/test_numeric.py::test_exact_literal_semantics_same_for_every_sql_entry_point \
    py-polars/tests/unit/sql/test_numeric.py::test_modulo
done
```

Rerun on a fresh build from `main` before closing 0. The full Polars unit suite and
DuckDB/PostgreSQL comparisons have not run. No Rust rule, planner change or new semantic decision.

## Clean checkout

On `dancsi/type-system` at `b828adfec4e2dc8d44a3c6dc42b881d162aa3067` (`origin/main`), the only
local changes were the 17 files under `tools/type-system/`. With
`make requirements PYTHON=python3.14` and `CARGO_PRIMARY_PACKAGE=1 make build` (CPython 3.14.11,
Polars 2.2.0, local `rt32`, no Spark frontend), the focused command above passed **682 tests on each
engine**. No expectation changed. The upstream subset and Spark capture/replay were not rerun as
part of this clean baseline.
