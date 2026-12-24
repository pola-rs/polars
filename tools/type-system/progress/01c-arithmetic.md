# 1C. Arithmetic across three personalities

**Question:** can the same planner carry arithmetic decisions for native Polars, Polars SQL and
Spark ANSI without collapsing different execution contracts? Base `66d4006bec`, local planner,
execution, bindings and typing-suite changes. Polars 2.2.0, CPython 3.14.11, local `rt32`.

## Scope and integration

- The [resolver](../../../crates/polars-plan/src/type_system.rs) covers `+`, `-`, `*`, `/`, `%` and
  the appropriate floor or truncating division. The SQL frontend already emits ordinary native `+`
  and `-` between columns. SQL `%` truncates; native `%` floors. Their `//` operators differ too.
- Native and SQL opt in for direct column pairs inside `_with_arithmetic_consumer` (formerly
  `_with_mul_consumer`). Other shapes use the existing planner. In particular, a compound parent
  need not be covered just because a child was. Some rules use existing binary and truncation
  lowering; this is not the removal of all legacy promotion logic.
- The private `_spark_ansi_arithmetic` constructor emits a DSL operation, not a Python evaluator.
  Spark operands can be typed columns, typed scalars or concrete child expressions. Spark calls
  always use [checked lowering](../../../crates/polars-plan/src/type_system/consumer.rs); they never
  retry native rules. No Connect server, session-wide language flag or Spark runtime is needed to
  run a query. See [ANSI-001](../decisions/ANSI-001.md).
- Native integer addition and Spark addition use the same `Arithmetic` IR node. The output dtype,
  operator and policy participate in equality and hashing. The optimized plan retains both
  `wrapping_add` and `checked_add` even for identical inputs. A serialized mixed query over
  `Decimal(10,2)` and `Decimal(20,6)` returns `Decimal(38,6)`, `Decimal(38,8)` and `Decimal(31,8)`
  respectively. `1.23 * 1.234567` returns `1.518517`, `1.51851741` and `1.51851741`.
- `FunctionExpr::SparkAnsi` is appended behind the feature. The all-features DSL schema hash
  changed. Plans containing this experimental operation require an enabled build. The GPU visitor
  does not implement the new arithmetic IR. No new default lowering is enabled.

## Reference and coverage

Fresh capture with PySpark 4.3.0, Temurin 21, ANSI and decimal precision loss enabled, UTC. The
reference and its dependencies stay under ignored `target/`. `verify` checks schema before
collection, then exact values and nulls or the expected execution error. `replay` still measures
language differences, not conformance.

| On each engine               | Result                                                                                                           |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| Rust ANSI vs Spark           | 322 matching schemas and values, one matching `ARITHMETIC_OVERFLOW`, one matching `DIVIDE_BY_ZERO`; 0 mismatches |
| Native and SQL vs legacy     | 320 column pairs per language (5 operators × 8 × 8); identical output dtypes and values                          |
| Original 682 baseline checks | Passed with the expanded consumer enabled                                                                        |
| Focused suite                | 1755 passed, including 55 direct rule checks                                                                     |

The 324 Spark cases include the same 320 column expressions, two orientations of a typed `Int32`
scalar and the two runtime errors. The eight types are four signed integers through `Int64`, two
floats and two decimals. Unsigned inputs and `Int128` have no Spark counterpart here. The offline
pytest suite uses a small independent reference subset; it does not embed the generated capture.
Changing a reference dtype, value or expected error separately made verification fail.

## Edge cases

- Spark `Float32 + Int8` and `Float32 / Float32` produce `Float64`. Two `Float32` operands retain
  their width for `+`, `-`, `*` and `%`. Mixed exact decimal arithmetic uses integer precisions 3,
  5, 10 and 20. A product of two `Decimal(20,6)` values caps at `Decimal(38,9)`.
- `is_integer()` includes unknown integer literals. A weak integer times a decimal initially reached
  an unreachable width match. Reject unknowns at the concrete boundary and accept the explicitly
  typed `Int32` control. This does not choose the 1D binding rule.
- Spark `1 / 640` with two `Decimal(38,0)` gives `0.001563`. A product reduced to scale 6 at
  `±0.0000025` gives `±0.000003`. Additional Spark probes included both signs, precision 38, wide
  products, decimal addition at a rounding tie and decimal overflow. Grouped and windowed decimal
  projections for the six operators passed full Arrow validation.
- `-5 DIV 2` gives `-2`, `-5 % 2` gives `-1`, and a null numerator masks a zero denominator. The
  Spark reference raises for the overflowing signed `Int64` quotient. With a decimal numerator,
  `9223372036854775808 DIV 1` returned `-9223372036854775808`; exceeding the decimal precision limit
  raised `NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION` instead.
- **Regression found and fixed:** `when(take).then(a / b)` with `take=[False, True]`, `a=[4, 3]` at
  scale 0 and `b=[0, 2]` at scale 1. Native in-memory raised before the experiment but the first
  lowering returned `[None, 1.5]`. The [MUL-001](../decisions/MUL-001.md) distinction now covers
  division too (`guard_errors`); native and SQL each match their own baseline.
- Four Polars SQL entry points agreed off/on for 12 projections over six positive, negative,
  boundary and nullable rows. Compared with DuckDB 2.0.1 and PostgreSQL 19 via PGlite 0.6.4: DuckDB
  uses floating decimal `/` and `//`, PostgreSQL truncates integer `/`, and output precisions
  differ. These are existing differences, not new SQL behavior.

## Reproduction

Here the optional PySpark package and Java runtime were installed under
`target/type-system-reference`. Set `PYTHONPATH` to that directory and `JAVA_HOME` to
`$PWD/target/type-system-reference/temurin/Contents/Home` for capture only. Neither is needed for
`verify`, `replay` or pytest.

```sh
CARGO_PRIMARY_PACKAGE=1 make build ARGS='--features polars-python/type-system'
ref=target/type-system-spark-4.3.0-ansi.json
# Only for a fresh capture, with PySpark 4.3.0 and Java 21 available:
SPARK_LOCAL_IP=127.0.0.1 JAVA_TOOL_OPTIONS="-Djava.io.tmpdir=$TMPDIR" \
  .venv/bin/python tools/type-system/spark_reference.py capture "$ref"
for engine in streaming in-memory; do
  export POLARS_ENGINE_AFFINITY=$engine POLARS_TIMEOUT_MS=60000
  .venv/bin/python tools/type-system/spark_reference.py verify "$ref"
  .venv/bin/python tools/type-system/spark_reference.py replay "$ref"
  .venv/bin/pytest -q tools/type-system
  PYTEST_XDIST_AUTO_NUM_WORKERS=4 .venv/bin/pytest -q -n auto py-polars/tests/unit
done
```

The default-marker upstream runs with the consumer off matched 1B: 33015 passed and 17 failed with
explicit streaming, 33031 passed and one failed in-memory. The same 16 plan assertions pass with
affinity unset. The other failure is Python semaphore creation in the sandbox. Running the
[1B upstream subset](01b-mul-consumer.md#reproduction) under `_with_arithmetic_consumer` gave 1223
passes with default or in-memory affinity and 1217 passes plus the same six plan failures with
explicit streaming. The full upstream suite was not run inside the private scope.

The final concrete-literal guard was added after the full upstream run; the focused suite, Spark
verification and opt-in upstream subset were rerun after it. The original 682 checks also passed on
both engines with the feature compiled out. Workspace all-feature and reduced `polars-plan` and
`polars-expr` checks passed, including enabling the planner without the execution feature.

## Costs and handoff

The [checked path](../../../crates/polars-expr/src/dispatch/arithmetic.rs) broadcasts scalars and
propagates nulls. It reuses existing kernels for exact decimal results and uses optional
`num-bigint` for division and reducing scales, where ties must round away from zero. This is a
reference implementation: it allocates per rounded value. No execution throughput claim.

Rerunning the [1B release benchmark](01b-mul-consumer.md#planning-cost) before the final weak
operand guard, with the loaded binary verified and tracing off, gave median optimized `explain()`
times of 8.11 → 8.44 µs (streaming) and 7.83 → 8.12 µs (in-memory) for native decimal
multiplication. All other measured differences were at most 1% in magnitude. This benchmark covers
planning and formatting, not Spark execution or allocator counts.

**Review before 1D.** No Spark Connect implementation, legacy mode, negative decimal scales,
cross-build IR compatibility test or production switch. The next question is how to carry weak
operands across operations, including the [string question](PROGRESS.md).
