# 1B. A shared native and SQL multiplication consumer

**Question:** can a typing decision drive the existing planner instead of predicting its answer?
Base `b828adfec4` plus 1A and the local planner, dispatch, Python binding and typing-suite changes.
CPython 3.14.11, Polars 2.2.0, `rt32`. The feature and the consumer are both opt-in.

## Where the decision goes

The [rule](../../../crates/polars-plan/src/type_system.rs) accepts two signed integers or two
decimals. The [consumer](../../../crates/polars-plan/src/type_system/consumer.rs) requires two
immediate column nodes. Native `Expr::BinaryExpr` and SQL `SqlBinaryOp::Mul` enter it separately
after their children are lowered. It reads the input schema, not the inferred product. Only
`Unsupported` continues down the old path. A SQL scale of 39 is `Invalid` even for empty input.

- **Signed columns, both languages.** Emit ordinary `*`, widening only the narrower input.
  [`process_binary`](../../../crates/polars-plan/src/plans/conversion/type_coercion/binary.rs) stops
  at equal types before `coerced_binop_dtype`;
  [`get_arithmetic_field`](../../../crates/polars-plan/src/plans/aexpr/schema.rs) returns the signed
  input field without choosing a supertype.
- **Native decimals.** Emit `DecimalArith::Mul` at the larger scale. No binary promotion,
  `get_arithmetic_field` decimal arm or kernel choice of scale.
- **SQL decimals.** Emit the same operation at the sum of the scales.
  [`lower_binary`](../../../crates/polars-plan/src/plans/conversion/dsl_to_ir/sql.rs) returns before
  literal adaptation and `decimal_arith`. The scale limit and diagnostic are shared with legacy SQL.

For `Int16(300) * Int32(400)`, the input cast survives disabling optimizer type coercion; it
disappears in the legacy plan with the same flags. For `1.23 * 1.234567` with the 1A types, native
returns `Decimal(38,6)` with `1.518517`; SQL returns `Decimal(38,8)` with `1.51851741`. Their
difference survives CSE and a `LazyFrame` serialization round trip after `collect_schema()`. No cast
of a completed product can recover those two digits.

The private `_with_mul_consumer(call, trace=True)` records which lowering ran and any fallback to
SQL, field promotion or binary coercion. The [checks](../tests/test_mul_consumer.py) require the
covered routes and explicitly exercise the fallback counters with `Float32 * Int32`. One `select`
currently lowers twice: `prepare_projection` uses a temporary arena to compute the schema and
`to_expr_irs` builds the real one. Each uses the same rule; the experiment does not cache decisions
between arenas or add another pass. Use fresh DSL plans and synchronous calls on the calling thread.
The switch does not propagate to workers or invalidate an already converted plan.

## Unselected rows

Initial counterexample ([MUL-001](../decisions/MUL-001.md)): let `a = [10**38 - 1, 3]` and
`b = [2, 4]` be `Decimal(38,0)`, and `take = [False, True]`. Evaluate
`when(take).then(a * b).otherwise(None)`. On the in-memory engine the native binary form raises on
the first row, while SQL's decimal function returns `[None, 12]`. Streaming returned `[None, 12]`
for both. Initially the consumer silently changed native in-memory behavior and CSE combined
equal-scale products.

The in-memory ternary uses `is_fallible_rec` to decide whether to filter the inputs of a branch. The
scaled product now carries `guard_overflow` in the experimental IR. It participates in equality and
hashing, not the kernel: **both** kernels still raise on evaluated overflow. Converting the
unguarded form back to DSL restores native multiplication. The public DSL encoding is unchanged;
cross-feature interchange of internal `ir_serde` plans has not been tested. The regression compares
against the original behavior rather than requiring an unselected branch to raise indefinitely.

## Reproduction

On the 1B commit the private scope is called `_with_mul_consumer`. From 1C onward use
`_with_arithmetic_consumer` in the upstream check below.

```sh
CARGO_PRIMARY_PACKAGE=1 make build ARGS='--features polars-python/type-system'
POLARS_TIMEOUT_MS=60000 .venv/bin/pytest -q tools/type-system -m resolver_only
for engine in streaming in-memory; do
  POLARS_ENGINE_AFFINITY=$engine POLARS_TIMEOUT_MS=60000 .venv/bin/pytest -q tools/type-system
  POLARS_ENGINE_AFFINITY=$engine POLARS_TIMEOUT_MS=60000 PYTEST_XDIST_AUTO_NUM_WORKERS=4 \
    .venv/bin/pytest -q -n auto py-polars/tests/unit
done
```

The typing suite passed **761 tests per engine**, including 43 direct rules. The 682 original checks
also passed separately with the feature compiled out, and with the consumer active throughout
`pytest.main`. For each engine and each language the 64 `mul_column_*` cases matched legacy values
and dtypes exactly: 20 used the consumer, 44 took explicit fallback. Additional probes covered both
operand orders, grouped and windowed products, precision 38, overflow, and all 25 ordered signed
pairs. Arrow validation was used for decimal results, not `Int128` (PyArrow rejected `_pli128`).

For an opt-in upstream check run this with each affinity, without xdist so planning stays on the
calling thread:

```sh
POLARS_TIMEOUT_MS=60000 .venv/bin/python - <<'PY'
import polars as pl
import pytest

paths = [
    "operations/arithmetic", "datatypes/test_decimal.py", "functions/test_when_then.py",
    "sql/test_numeric.py", "sql/test_serialization.py",
]
args = ["-q", "-n", "0", *("py-polars/tests/unit/" + p for p in paths)]
status, _ = pl._plr._with_mul_consumer(lambda: pytest.main(args))
raise SystemExit(status)
PY
```

In-memory and default affinity: 1223 passed. Explicit streaming: 1217 passed; six previously
observed `test_when_then.py` plan assertions failed. Four skipped in each run.

## Reference values

On one table with `Decimal(10,2)`, `Decimal(20,6)`, `Int16` and `Int32`, all four SQL entry points
with the consumer off and on matched DuckDB 2.0.1 and PostgreSQL 19.0 (PGlite 0.6.4) in both operand
orders. Six rows covered positive and negative products, `0.05 * 0.03`, maximum input decimals, and
nulls on each side. Native PostgreSQL `initdb` was blocked by sandbox shared-memory permissions; the
PostgreSQL reference used the in-memory WebAssembly build. Integer outputs were 32-bit. Decimal
results were Polars `Decimal(38,8)`, DuckDB `DECIMAL(30,8)` and PostgreSQL `numeric`. Polars
deliberately widens precision to 38; see the
[2.0 notes](../../../docs/source/releases/upgrade/2.md#use-sql-result-scales-for-decimal--and--in-sql).

## Planning cost

```sh
make build-release ARGS='--features polars-python/type-system'
cmp "$(.venv/bin/python -c 'import polars as pl; print(pl._plr.__file__)')" \
    target/release/lib_polars_runtime.dylib
for engine in streaming in-memory; do
  POLARS_ENGINE_AFFINITY=$engine .venv/bin/python tools/type-system/bench_mul.py \
    > "target/mul-$engine.json"
done
```

Median microseconds per optimized `explain()` including plan formatting, not execution. The
[benchmark](../bench_mul.py) interleaves 20 pairs of batches in one verified release build,
switching the consumer outside the timed region. The mechanism check runs before timing; neither
mode collects traces during timing.

| Projection                   | Streaming off → on | In-memory off → on |
| ---------------------------- | -----------------: | -----------------: |
| Signed, mixed widths         |        8.81 → 8.79 |        8.71 → 8.70 |
| Native decimal               |        8.06 → 8.34 |        7.96 → 8.25 |
| SQL decimal                  |        8.61 → 8.53 |        8.47 → 8.35 |
| 64 signed products           |    111.82 → 112.20 |    103.35 → 103.82 |
| Left-deep sum of 64 products |  1011.30 → 1007.00 |    997.05 → 992.65 |
| Same product, 64 aliases     |      96.15 → 96.43 |      93.54 → 93.63 |

Native decimal changed most, about 0.3 µs. Its binary node becomes a function with a two-element
input vector, and the displayed plan also changes. SQL reuses its existing input vector. These
numbers do not isolate allocation costs or compare with compiling the feature out.

## Handoff

The full upstream unit runs (feature compiled in, consumer off) matched
[1A](01a-native-mul.md#results-and-handoff): 33015 passed and 17 failed with explicit streaming,
33031 passed and one failed in-memory. The 16 streaming plan assertions passed with affinity unset.
The serialization test still fails at Python semaphore creation. The full suite was not run inside
the consumer scope; the targeted upstream runs above were.

`cargo check --workspace --all-targets --all-features --target-dir target/rust-analyzer`,
`polars-plan` checks with `--no-default-features` and each of `type-system`, `dtype-decimal` and
both together, all-feature Clippy on the three touched crates and `make fmt` passed.

**Proceed to 1C as an experiment, not a default switch.** The rule now drives real lowering.
Preserve the distinction between an unsupported pair, a rejected call and an execution error. No
Spark implementation, reference capture or replay in this slice.
